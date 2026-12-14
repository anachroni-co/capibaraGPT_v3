#!/usr/bin/env python3
"""Offline native CapibaraGPT next-token pretraining with JAX."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from training.hpc.experiment_config import ExperimentConfig
    cfg = ExperimentConfig.load(args.config)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline",
                      JAX_PLATFORMS=cfg.platform,
                      CAPIBARA_LOCAL_DEVICE_COUNT=str(cfg.devices_per_node))
    from training.hpc.jax_distributed import initialize_jax, data_parallel_mesh
    topology = initialize_jax()
    import jax
    try:
        run(cfg, args.resume, topology, data_parallel_mesh())
    finally:
        if topology.process_count > 1:
            jax.distributed.shutdown()


def run(cfg, resume, topology, mesh):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax.training.train_state import TrainState
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax.experimental import multihost_utils
    from config.model_config import get_preset_config
    from models.lmtp_flax import SlimFlaxModel
    from training.hpc.distributed_dataset import DistributedTokenDataset
    from training.hpc.jax_trainer import build_train_step, global_microbatches
    from training.hpc.jax_checkpoint import save_full_state, restore_full_state

    if jax.local_device_count() != cfg.devices_per_node or jax.device_count() != cfg.devices_per_node * topology.process_count:
        raise RuntimeError("Allocation does not match experiment device count")
    if any(d.platform != cfg.platform for d in jax.devices()):
        raise RuntimeError("Unexpected device platform")
    model_cfg = get_preset_config(cfg.preset)
    if cfg.seq_len > model_cfg.max_position_embeddings:
        raise ValueError("Sequence length exceeds model context")
    model = SlimFlaxModel.from_config(model_cfg, dtype=jnp.bfloat16 if cfg.precision == "bf16" else jnp.float32)
    dataset = DistributedTokenDataset(cfg.dataset_dir, cfg.seq_len,
        cfg.batch_per_device * cfg.devices_per_node, topology.process_count,
        topology.process_index, model_cfg.vocab_size, cfg.dataset_manifest_sha256)
    # Compare immutable dataset fingerprints before any training collective.
    digest = np.frombuffer(bytes.fromhex(dataset.fingerprint), dtype=np.uint8)
    gathered = np.asarray(multihost_utils.process_allgather(digest)).reshape(-1, 32)
    if not np.all(gathered == digest):
        raise RuntimeError("Dataset differs across nodes")
    # Each rank observes its actual environment, then checks matching provenance.
    from training.hpc.runtime_provenance import collect_runtime, digest as provenance_digest, emit_runtime
    provenance = collect_runtime(repo=Path(__file__).resolve().parents[1], cfg=cfg,
        dataset_sha256=dataset.fingerprint, model_config=repr(model_cfg),
        process_count=topology.process_count, local_devices=jax.local_device_count(),
        global_devices=jax.device_count(), device_kinds=[d.device_kind for d in jax.devices()],
        tokenizer_sha256=dataset.tokenizer_sha256)
    observed = np.frombuffer(bytes.fromhex(provenance_digest(provenance)), dtype=np.uint8)
    all_observed = np.asarray(multihost_utils.process_allgather(observed)).reshape(-1,32)
    if not np.all(all_observed == observed):
        raise RuntimeError("Runtime provenance differs across nodes")
    if topology.process_index == 0:
        emit_runtime(provenance,sys.stdout)
    rep = NamedSharding(mesh, P())
    base_key = jax.random.PRNGKey(cfg.seed)

    def init():
        params = model.init(base_key, jnp.ones((1, cfg.seq_len), dtype=jnp.int32))["params"]
        return TrainState.create(apply_fn=model.apply, params=params,
                                 tx=optax.adamw(cfg.learning_rate))

    state = jax.jit(init, out_shardings=rep)()
    metadata = {k: v for k, v in asdict(cfg).items()
                if k not in {"max_steps", "save_every", "dataset_dir", "checkpoint_dir", "restore_checkpoint"} and (k != "dataset_manifest_sha256" or v is not None)}
    metadata.update(dataset=dataset.fingerprint, processes=topology.process_count,
                    objective="next_token_v1", model_config=repr(model_cfg))
    root = Path(cfg.checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = sorted((p for p in root.glob("step-*") if p.is_dir()
                       and (p / "training_metadata.json").is_file()
                       and p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))
    if cfg.restore_checkpoint is not None:
        if resume or any(root.iterdir()):
            raise ValueError("Pinned restore requires a fresh output directory and no --resume")
        source = Path(cfg.restore_checkpoint)
        resolved_source = source.resolve(strict=True)
        resolved_root = root.resolve(strict=True)
        if resolved_root == resolved_source or resolved_root in resolved_source.parents or resolved_source in resolved_root.parents:
            raise ValueError("Restore source and output overlap")
        if source.is_symlink() or not (source / "training_metadata.json").is_file():
            raise ValueError("Pinned checkpoint metadata unavailable")
        state = restore_full_state(source, state, metadata)
        if int(state.step.addressable_data(0)) != int(source.name[5:]):
            raise ValueError("Checkpoint step does not match pinned directory")
    elif resume:
        if not existing:
            raise FileNotFoundError("No complete checkpoint to resume")
        state = restore_full_state(existing[-1], state, metadata)
    elif any(root.iterdir()):
        raise FileExistsError("Use a fresh checkpoint directory or explicit --resume")

    step_fn = build_train_step(model, mesh, cfg.accumulation)
    start = int(state.step.addressable_data(0))
    if start >= cfg.max_steps:
        raise ValueError("Checkpoint already meets or exceeds target steps")
    for step in range(start, cfg.max_steps):
        begin = time.monotonic()
        ids, labels = global_microbatches(dataset, step, cfg.accumulation, mesh)
        key = jax.device_put(jax.random.fold_in(base_key, step), rep)
        state, loss = step_fn(state, ids, labels, key)
        value = float(loss.addressable_data(0))
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite training loss")
        tokens = dataset.global_batch * cfg.seq_len * cfg.accumulation
        if topology.process_index == 0:
            print(json.dumps({"step": step + 1, "loss": value, "tokens": tokens,
                "tokens_per_second": tokens / max(time.monotonic() - begin, 1e-9)}), flush=True)
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.max_steps:
            save_full_state(root / f"step-{step+1:012d}", state, metadata)


if __name__ == "__main__":
    main()

# Training on MareNostrum 5 (EuroHPC) — status and plan

> **Status: NOT READY — pending work.** Last reviewed: 2026-12-07.
> Tracking items: `BACKLOG.md` ISSUE-009 … ISSUE-013.
> Read this file first when resuming the MareNostrum 5 work in a new session.

## 1. Summary

CapibaraGPT v3 cannot run a training job on MareNostrum 5 today. There is a
partial EuroHPC layer in `training/hpc/` and `scripts/`, but:

1. `scripts/train_eurohpc.py` has **no training loop** (it stops at a
   `TODO: Initialize model, optimizer, dataloader`).
2. The script **does not start**: `ImportError: cannot import name
   'EuroHPCTrainer' from 'training.hpc'`.
3. The HPC layer targets **PyTorch** (DeepSpeed / FSDP / DDP), but the
   model is **JAX/Flax**; there is no PyTorch model in the repo.
4. There is **no MareNostrum 5 SLURM script**, and some of the MN5 specs in
   the code are unverified or likely wrong.
5. Nothing is prepared for an **offline** environment (compute nodes have no
   internet access).

**Decision (2026-12-07): train in JAX on GPU, do not port to PyTorch.** JAX
runs on NVIDIA H100 (`jax[cuda12]` or NVIDIA's JAX container), multi-node via
`jax.distributed.initialize()` (auto-detects SLURM), with `jax.sharding`
(`Mesh`, `NamedSharding`) for data/parameter sharding and NCCL underneath.
Rewriting the model in PyTorch would cost more than writing the JAX loop. The
PyTorch-only parts of `training/hpc/` (`deepspeed_config.py`,
`fsdp_wrapper.py`, torch path of `distributed_init.py`) are not used by this plan.

## 2. Target system (verify every item against the BSC user guide)

| Item | Value in code / assumed | Status |
|---|---|---|
| Partition | Accelerated partition ("ACC") | to verify (partition/QoS names, e.g. debug QoS) |
| GPUs per node | 4 × NVIDIA H100 | believed correct |
| GPU memory | `80` GB in `training/hpc/eurohpc_config.py` | **likely wrong: 64 GB per H100 on MN5 ACC** |
| CPUs per node | 2 × Intel Xeon Sapphire Rapids | to verify (cores per task) |
| Interconnect | InfiniBand NDR | to verify (NCCL IB settings, interface names) |
| Storage | GPFS | to verify (project / scratch paths, quotas) |
| Modules | `cuda/12.2`, `cudnn/9.0`, `nccl/2.19`, `python/3.11` | **unverified, probably invented** |
| Containers | Singularity/Apptainer | to verify (how images are built and run) |
| Internet on compute nodes | none | plan for fully offline jobs |
| Hostname detection | `mn5` / `marenostrum` in hostname | to verify on a login node |

## 3. What already exists and can be reused

| Component | Path | Reuse |
|---|---|---|
| System config + MN5 entry + hostname detection | `training/hpc/eurohpc_config.py` | yes, after fixing specs (ISSUE-011) |
| SLURM env detection / launcher | `training/hpc/slurm_launcher.py` | yes |
| Checkpoint manager (rotation, latest) | `training/hpc/checkpoint_manager.py` | maybe — check vs. Orbax (ISSUE-010) |
| DeepSpeed / FSDP / torch DDP | `training/hpc/deepspeed_config.py`, `fsdp_wrapper.py`, `distributed_init.py` | **no** (PyTorch only) |
| SLURM scripts for Leonardo / LUMI / JUWELS | `scripts/slurm/train_7b_*.sh` | template only (they launch the empty script) |
| Flax model with 1.5b / 3b / 7b presets | `models/lmtp_flax.py` (`SlimFlaxModel`, `LMTPWrapper`) | yes |
| Flax train state + Orbax save/load | `training/lmtp_flax_trainer.py` | yes |
| Single-host JAX training with resume, bf16, grad accum, jit/pmap | `scripts/launch_axion_training.py` | base for the GPU loop |
| Shard data loader (`.npy` from `scripts/prepare_corpus.py`) | `training/data_loader.py` | yes; needs per-process sharding |

## 4. Pending work (in order)

Each step maps to a `BACKLOG.md` item with exit criteria.

1. **ISSUE-009 — Fix `training/hpc` so `scripts/train_eurohpc.py` starts.**
   Two different `DistributedBackend` enums exist (`distributed_init.py`:
   NCCL…, `eurohpc_config.py`: DEEPSPEED/FSDP/DDP) and the package
   `__init__.py` does not export `EuroHPCTrainer`. This is also why
   `tests/unit/test_hpc_module.py::TestIntegration::test_full_config_pipeline`
   fails on `main` (`DistributedBackend` has no `DEEPSPEED`).
2. **ISSUE-010 — JAX multi-node GPU training loop.** Model, sharded data,
   optimizer, bf16, gradient accumulation, Orbax checkpoints, automatic resume,
   logging from process 0 only. Replace the `TODO` in `scripts/train_eurohpc.py`
   (or add a dedicated JAX entry point) and add a `jax` backend option.
3. **ISSUE-011 — MareNostrum 5 SLURM script and verified specs.**
   `scripts/slurm/train_*_marenostrum5.sh` using `srun` (one process per GPU or
   per node), correct partition/QoS/account placeholders, modules or container,
   NCCL environment, and corrected `SystemSpecs` (GPU memory, modules).
4. **ISSUE-012 — Offline environment.** Apptainer image with pinned JAX/CUDA
   versions; data shards, tokenizer and initial weights pre-staged on GPFS;
   `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `WANDB_MODE=offline` (sync
   later from a login/transfer node); no code path that downloads at runtime.
5. **ISSUE-013 — Validation runs before a large allocation.** 1 node on the
   debug QoS (smoke), then 2 and 4 nodes (scaling), measuring tokens/s per GPU
   and checking checkpoint/resume after a killed job.

## 5. Access (not code)

Compute hours on MareNostrum 5 are obtained through EuroHPC access calls
(e.g. development / benchmark access for the validation runs, then a larger
allocation). Values the job scripts need from the allocation: SLURM account,
partition/QoS names, project and scratch paths on GPFS.

## 6. Verification snippets

```bash
# Currently fails with ImportError (ISSUE-009)
python scripts/train_eurohpc.py --system marenostrum5 --nodes 4 --dry-run

# Currently fails on main (ISSUE-009)
pytest tests/unit/test_hpc_module.py -q
```

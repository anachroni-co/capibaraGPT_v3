# Training on MareNostrum 5 (EuroHPC) — status and plan

> **Status: code path ready for validation, not run on MN5 in its current version.**
> Last reviewed: 2026-12-21 (`main@7cd92a6`).
> Tracking items: `BACKLOG.md` ISSUE-010 … ISSUE-013 (ISSUE-009 resolved).
> Operational gates V05–V08: `docs/guides/training-studio-handoff.md`.
> Read this file first when resuming the MareNostrum 5 work in a new session.

## 1. Summary

Since 2026-12-07 the native JAX path has been built and tested on CPU, but no
job of the current version has run on MareNostrum 5:

1. **Entry point**: `scripts/train_jax_hpc.py` initialises `jax.distributed`
   from SLURM, builds a global data-parallel `Mesh`, shards token shards per
   process, supports bf16 and gradient accumulation and writes Orbax
   full-state checkpoints with explicit resume (`CAPIBARA_RESUME=1`).
   Parameters and optimizer state are **replicated** (no parameter sharding)
   and only the next-token loss is trained (no auxiliary L-MTP heads).
2. **Job template**: `scripts/slurm/train_marenostrum5.sh` (one task per
   node seeing its 4 GPUs, offline flags, account/partition/QoS supplied at
   `sbatch` time). `scripts/hpc_jax_smoke.py` is the collective smoke test,
   run in CI on CPU with 2 simulated devices.
3. **Control plane**: the MareNostrum 5 provider, read-only SLURM association
   and module discovery, runtime wheelhouse and code staging, budgets and
   UNCERTAIN reconciliation live in `training/hpc/` and `services/training/`
   and are driven from the Training Studio. No GPU job is ever dispatched
   automatically.
4. **Legacy script**: `scripts/train_eurohpc.py` starts again (`--dry-run`,
   `--generate-slurm`) and `tests/unit/test_hpc_module.py` passes, but it
   still describes the PyTorch/DeepSpeed path and is **not** used by this plan.
5. **Still unverified**: MN5 `SystemSpecs` in code (GPU memory, modules), the
   real account/partition/QoS of the allocation, the offline environment on a
   compute node, and any throughput or resume measurement.

BSC workshop (2026-12-15): login and transfer endpoints, SSH aliases and the
"one-GPU diagnostic first" rule are summarised in
`docs/guides/training-bsc-workshop.md`. A manual GPU job, an isolated JAX
smoke test and a manual code transfer were done there; they are background
evidence, not tests of the current code, and the workshop reservation has
expired.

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

## 3. What exists and is used by this plan

| Component | Path | Status |
|---|---|---|
| JAX distributed runtime, data-parallel mesh | `training/hpc/jax_distributed.py` | CI on CPU (2 simulated devices) |
| Train step, accumulation, global microbatches | `training/hpc/jax_trainer.py` | unit test with Orbax checkpoint |
| Orbax full-state checkpoints, resume | `training/hpc/jax_checkpoint.py` | exact continuation not yet validated |
| Native entry point | `scripts/train_jax_hpc.py` | not run on GPU |
| MN5 job template | `scripts/slurm/train_marenostrum5.sh` | placeholders; not submitted |
| Collective smoke test | `scripts/hpc_jax_smoke.py` | CI on CPU; workshop run was manual |
| MN5 provider, SLURM client | `training/hpc/providers/marenostrum5.py`, `training/hpc/remote/slurm_client.py` | tests use a fake provider |
| Runtime wheelhouse and code transfer | `services/training/runtime_wheelhouse.py`, `services/training/runtime_transfer.py` | not staged on MN5 |
| System config + MN5 entry | `training/hpc/eurohpc_config.py` | specs unverified (ISSUE-011) |
| Flax model | `models/lmtp_flax.py` (`SlimFlaxModel`) | yes |
| DeepSpeed / FSDP / torch DDP, `scripts/train_eurohpc.py` | `training/hpc/` | **not used** (PyTorch only) |

## 4. Pending work (in order)

Each step maps to a `BACKLOG.md` item with exit criteria.

1. **ISSUE-011 — Verified system and allocation.** Confirm GPU memory,
   modules or container, NCCL/IB settings, account, partition, QoS and GPFS
   paths with BSC; correct `SystemSpecs`. Read-only preflight first (gate V05).
2. **ISSUE-012 — Offline environment.** Stage a pinned JAX/CUDA environment
   (wheelhouse or Apptainer/Singularity image), code, token shards and
   tokenizer onto GPFS from a transfer node with verified inventories (V06).
3. **ISSUE-013 — Validation runs.** Authorized one-GPU diagnostic, then one
   full node, a small CapibaraGPT run with Orbax restore (V07, V08), then 2
   and 4 nodes for tokens/s per GPU and a killed-job resume test.
4. **ISSUE-010 — Scale the loop.** Parameter/optimizer-state sharding, L-MTP
   heads and validated multi-host Orbax restore before large presets.

## 5. Access (not code)

Compute hours on MareNostrum 5 are obtained through EuroHPC access calls
(e.g. development / benchmark access for the validation runs, then a larger
allocation). Values the job scripts need from the allocation: SLURM account,
partition/QoS names, project and scratch paths on GPFS.

## 6. Verification snippets

```bash
# Collective smoke test on CPU (as in CI)
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
    python scripts/hpc_jax_smoke.py --platform cpu --expected-local-devices 2

# Unit tests of the JAX trainer and the legacy HPC module
pytest tests/unit/test_hpc_jax_training.py tests/unit/test_hpc_module.py -q

# Legacy PyTorch path (starts again; not used by this plan)
python scripts/train_eurohpc.py --system marenostrum5 --nodes 1 --dry-run
```

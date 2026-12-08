# JAX HPC runtime — first validation gate

Use one SLURM task per node, with all allocated GPUs visible to that process.
The runtime initializes JAX before device discovery and constructs a global
data-parallel mesh. This is not parameter sharding or a training loop.

Local CPU test:
```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 python scripts/hpc_jax_smoke.py --platform cpu --expected-local-devices 2
```

On an already allocated, correctly configured GPU job (not a submission template):
```bash
srun --ntasks-per-node=1 python scripts/hpc_jax_smoke.py --expected-local-devices 4
```

Verify partition, account, GPU visibility, installed JAX/CUDA and site-approved
launch options before executing. No automatic download or submission is performed.
The next gate is a real Flax optimizer step with globally sharded data, followed
by Orbax full-state checkpoint and restore. The Axion weights-only pickle
checkpoint is not sufficient for exact resumption.

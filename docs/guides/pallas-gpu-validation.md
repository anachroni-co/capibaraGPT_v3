# Experimental Pallas GPU validation

The shared Pallas scan supports an explicit target="gpu" using Triton lowering
on the pinned JAX 0.4.38 API. This is not a certified H100 kernel.
The backward uses JAX reference replay, not native Triton gradients.
Do not enable it by default or replace the existing HPC backend.

Inside an allocated NVIDIA GPU job, using the site's approved CUDA/JAX environment:

```sh
nvidia-smi
python -c 'import jax; print(jax.__version__, jax.devices()); assert jax.default_backend()=="gpu"'
python -m pytest tests/unit/test_pallas_scan.py -v -rs
```

Record GPU model, driver, JAX/jaxlib versions, commit, test outcomes and skips.
Native GPU cases must execute, not skip. CPU interpreter results are not GPU certification.
Compare forward, final state and all six gradients with the reference.
Before performance claims, measure synchronized warm execution separately from compilation,
and record peak device memory for forward and backward across sequence lengths.
No multi-node scaling or SLURM integration is claimed by this change.

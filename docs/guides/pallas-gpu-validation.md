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

## Strict native correctness gate — TPU and GPU

Use only an existing authorized accelerator allocation. In a single-process,
single-visible-device environment, inspect exact backend and device_kind first:

```sh
python -c 'import jax; print(jax.default_backend(), [(d.platform,d.device_kind) for d in jax.local_devices()])'
```

Record the exact code revision, driver/runtime configuration and loaded libtpu
on TPU (package metadata alone does not establish which library was loaded).

```sh
python -m scripts.validate_pallas_native --target tpu --device-kind 'TPU v5 lite' --runtime-id '<revision>-<runtime>' --report tpu-native.json
```

For GPU change target to gpu and use the exact NVIDIA device_kind reported above,
e.g. H100 on MareNostrum-5. Do not copy the example kind if the device reports a
different name. The CLI refuses backend/device mismatches, missing libtpu
package metadata on TPU, multiple devices/processes, nonzero pytest status,
empty/partial selection and skips/xfails. Use a fresh report filename per run.
It checks seven native cases (one forward, two VJP, four mask/reset cases).
This is a correctness gate for the Capibara prototype only, not a performance
claim or a guarantee of upstream compiler correctness.

For RD-10 separately run the original reproducer from
[JAX #43652](https://github.com/jax-ml/jax/issues/43652) in an isolated compatible
TPU v5e environment. Check the actual values and explicit OK output for bool
and int32 flags, not exit status alone. Record JAX, jaxlib, libtpu, device,
revision, all individual outcomes and whether the interpreter or native path
ran. Do not downgrade or upgrade the stable environment just to reproduce the
issue. Missing native evidence, wrong output, failure to compile or skipped
cases means NO-GO for Pallas activation. Passing either check does not imply
the other passed. Performance and memory profiling are separate later gates.

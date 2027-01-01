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

## RD-10 combined gate (TPU v5e only)

Use a clean checkout of this experimental branch in a **previously authorized**
single-chip TPU v5e allocation. No dependency installation, cloud provisioning
or remote submission is performed by this command.

Copy the Python block from [JAX #43652](https://github.com/jax-ml/jax/issues/43652)
to a local `min_repro.py` after reviewing it. The original source is not
vendored or downloaded by the gate. The UTF-8 block as retrieved from the issue
has SHA-256 `8aea30ea15a33479495047f1ee92956ef0defc9d4dcff46df351aa306b3f4207`,
with LF line endings and exactly one final newline. The gate rejects changes
apart from CRLF conversion or restoring a missing final newline. It executes
a verified temporary copy, not an arbitrary supplied script.

```sh
python -m scripts.validate_rd10 --repro /path/to/min_repro.py --runtime-id '<revision>-<driver-loaded-libtpu-config>' --report rd10-v5e.json
```

The preflight is a separate process, verifies one TPU with JAX device_kind
`TPU v5 lite`, one process, jax/jaxlib/libtpu package versions, and a clean
tracked Git checkout. Record the *loaded* libtpu identity separately in
runtime-id: package metadata alone does not prove which shared library loaded.
The checked device kind is deliberately exact; an unknown alias is NO-GO
until explicitly investigated. No main-branch environment changes.

The campaign rotates three repetitions of native bool, native int32 and
interpreted bool. Each invocation must report the same device, versions and
mode, both expected grid values and explicit OK with zero exit status.
The known wrong-output pattern is recorded separately as
`reported_regression_observed`, never GO. Compile/runtime errors, timeouts,
missing or ambiguous evidence stop the campaign; no native Capibara tests
follow a failed upstream repro. When all nine observations pass, the seven
Capibara native tests execute in a separate process on the same recorded
runtime. The report must match identity, versions and exact test count; skips,
xfails, wrong backend, failures or missing reports are NO-GO.

The JSON report includes Git revision, source digest, preflight, raw stdout
and stderr, individual outcomes and native report; choose a fresh report path.
Review output before sharing. The default 120-second per-process timeout
bounds ten preflight/repro processes plus a 300-second native gate (worst-case
25 minutes excluding overhead and Git queries); this is not a reservation
or cost estimate. Use only a permitted allocation. CPU CI tests the gate
with synthetic process outputs; they do not prove TPU correctness. A passing
result applies only to the exact tested environment and does not approve
Pallas automatic selection, performance claims or a new dependency version.

## Fase 4 — bounded XLA/Pallas comparison

Run the native correctness gate again on the **same clean Git revision and
exact runtime** as the benchmark: the native gate now records the verified
revision. TPU uses the combined RD-10 report, GPU uses the stand-alone native
gate report. A report produced on an older revision is not sufficient.
The benchmark verifies device kind, versions, runtime-id and seven native
results; for TPU it additionally checks all nine RD-10 process outputs.
These are trusted local evidence files, not signed attestations.

```sh
python -m scripts.benchmark_scan_dispatch --runtime-id '<same-runtime-id>' --native-evidence rd10-v5e.json --length 128 --dim 128 --state-size 8 --dtype float32 --seed 0 --report scan-v5e-seed0.json
```

For H100 substitute the GPU correctness report and use the exact device kind
and runtime identified by that report. Repeat with seeds 1 and 2, BF16,
and progressively larger shapes within the workload and coefficient budgets,
subject to authorized accelerator time. The CLI does not start cloud resources
or remote jobs. Without native evidence the original XLA-only pilot remains
available; no Pallas candidate is attempted.

Each candidate uses identical synthetic inputs, mask/reset patterns and loss.
Return full forward output, final state and all six gradients; use an
independent NumPy forward oracle plus JAX sequential gradient parity.
Validate every timed result outside its timed interval. Warm each compiled
candidate, then rotate execution order per round and synchronize all leaves.
Report raw samples, median/min/max latency, positions/s (not full-model
tokens/s), speedup versus XLA sequential and compilation duration including
lowering (possibly cached; not a cold compilation guarantee).
Pallas uses the existing reference-replay VJP, not an accelerated native
backward kernel. Reject compilation/execution/parity failures from timing
summaries. Pallas is NEVER eligible for automatic profile selection.

Report compiler buffer estimates (argument + output + temporary minus alias,
when supported) and allocator snapshots before/after the campaign. Several
compiled candidates are resident during round-robin timing, and allocator
peaks are cumulative; these are not per-kernel hardware peak memory.
`peak_memory_bytes` remains null. Real per-candidate peaks require isolated
process profiling on the accelerator. No claim is made about overall model
training throughput or energy. A GO for timing is not a GO for production.

# HPC Studio scientific workflow
TPU work is deferred; the preflight remains disabled. The Phoenix operator
can collect per-attempt provenance, read local evidence, preview manifest v2
and explicitly enqueue that exact reviewed snapshot. No GitHub publication
or compute submission is triggered. Server keeps at most 16 recent previews
in memory, indexed by experiment and digest; eviction/restart requires a
fresh review. A browser cannot substitute arbitrary scientific evidence.
The existing direct queue endpoint remains for API clients. Remote snapshot
collection is synchronous and may exceed the UI timeout; async monitoring
and desktop packaging remain pending. The HTTP integration fixture uses the
MN5 provider identifier with a simulated implementation, never real SSH.

## Experimental XLA scan profiles (phase 6)

The local control plane now reads the same versioned SQLite scan evidence
catalog used by the benchmark CLI. No new database, worker, GPU dependency,
scheduler permission or automatic import is introduced. The shared
`scan_profiles` Python package contains the pure planning and evidence logic;
the previous `models.scan_dispatch`, `models.scan_profile_catalog` and
`scripts.scan_profile_catalog` interfaces remain compatible.

1. On a previously authorized single-device accelerator, use the
   [phase 5 protocol](pallas-gpu-validation.md#fase-5--perfiles-xla-reproducibles-y-catálogo-local)
   to capture a fresh target and produce at least three reviewed XLA reports.
   The runtime ID must accurately identify the driver, loaded libraries and
   settings, and must **not** contain credentials.
2. On the CPU control plane, import reviewed reports explicitly into the
   configured `studio_db`, not a separate database. From a source checkout
   use `python -m scan_profiles.cli --db /path/to/studio.sqlite import scan-seed-0.json`
   (repeat for every report). In the Linux development package, run the same
   module using the bundled controller Python from the controller directory.
   The CLI has no network access or JAX dependency.
3. In Training Studio, open **Perfiles experimentales XLA**, paste the
   current `target.json` and choose **Solo objetivo (sin experimento)**.
   The result is a standalone recommendation, not an actual runtime switch.
   The authenticated local endpoint accepts only bounded target JSON and an
   optional existing experiment/attempt identity. It reuses stored digests
   and the exact-match selector, works with remote connectivity disabled,
   and never opens a user-provided path, imports evidence, launches SSH or
   authorizes submission.
4. Review the medians (milliseconds), worst paired ratio, coefficient
   estimates, compiler-estimated byte ranges (only when all accepted seeds
   report consistent counters), seed count and original report SHA-256s.
   Missing or inconsistent compiler estimates are N/D; physical per-kernel
   peak memory remains null. CI fixtures are deliberately synthetic.
5. Optionally select a confirmed attempt from the current experiment to
   contrast the target with its stored runtime observation. The controller
   revalidates the observation digest and schema and checks actual topology,
   platform/device kind, clean source revision, JAX/jaxlib versions,
   batch/context and requested precision. Missing or incompatible evidence
   blocks the recommendation. MN5's current runtime contract has four GPU
   per node, whereas this pilot is single-device. Even a matching subset
   cannot prove the loaded driver/flags/libtpu or operation D/N: existing
   provenance v1/v1.1 does not record them. Therefore no attempt-bound
   recommendation is emitted in this phase. This is intentional fail-closed
   behavior, not a diagnosis of a GPU failure.

No profile is applied to a training configuration, no Pallas is enabled,
and no cost or throughput improvement is certified. The UI is local to the
experimental branch and is not deployed to users. Remaining gates: real
TPU/GPU reports, isolated hardware peak memory, multi-device profiling and
an explicit review of provenance and training-level integration.

### Phase 7 — v2 local multi-device evidence

The same local lookup accepts v2 targets from the
[distributed pilot](pallas-gpu-validation.md#fase-7--perfil-distribuido-v2-un-proceso-varios-dispositivos).
It displays device count, global batch, simulation/hardware class and, after
three complete seeds, paired strong-scaling and pmean/control timing.
These are synthetic scan observations, not end-to-end training speed or
network bandwidth. The controller does not infer a match from device count:
four-device MN5 evidence may match the count, but ordered topology, loaded
runtime configuration and effective scan dimensions remain unobserved by the
current attempt provenance. The attempt-bound lookup still returns no
recommendation. Version 1 lookup, offline operation and explicit report
import continue unchanged.

### Coordinated multi-process diagnostics (phase 8)

The same local control-plane SQLite file can store complete, reviewed rank
campaigns in a dedicated `scan_multihost_evidence_v1` table via
`scripts.benchmark_scan_multihost import`. This is a separate diagnostic
contract: rank evidence is reconstructed and hashes verified before import
and on read; no candidate is selected and no runtime attempt is bound to
it. Existing v1/v2 recommendation endpoints and dashboard are unchanged.
The two-process CPU CI only verifies JAX collective coordination and
synthetic numerical parity; MN5/TPU hardware execution is pending.
See the [coordinated pilot guide](pallas-gpu-validation.md#fase-8--diagnóstico-coordinado-multiproceso).

### Isolated physical-campaign protocol (phase 9)

The experimental `scripts.benchmark_scan_physical` CLI plans bounded
three-seed campaigns, runs only inside an existing allocation, assembles
the six fresh candidate groups and persists their original rank receipts
in the existing local SQLite file (`scan_physical_campaigns_v1`).
The physical gate is independent of the v1/v2 recommendation endpoint,
phase 8 diagnostic table and training attempts. It evaluates exact
observed runtime/topology, per-seed latency, numerical parity and
isolated-process allocator high-water; a positive result only permits
manual full-model validation. Unavailable counters or CPU simulation
block the gate; physical HBM peak is not claimed. No remote scheduler
integration, Pallas activation or automatic profile change.
See the [physical campaign guide](pallas-gpu-validation.md#fase-9--campañas-aisladas-para-h100-y-tpu-v5e).

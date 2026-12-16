# Capibara Evolution Engine — phase 1–3 foundation

## Audit baseline
Review of main at 2fd8a2b7f5a106cbfe828bf84b47b1b162e1df2e (PR #166).
* `services/training/github_registry.py`, publication service and outbox already
  publish immutable sanitized snapshots to the designated **private**
  capibara-training-registry. They do not publish model tensors. Do not copy
  weights or private metadata to the public source repository.
* `registry_versions.py` explicitly forbids marking v2 inventory rows as
  hash/restore-verified. Keep the existing version and canonical bytes unchanged.
  Evolution records are a derived metadata contract, not another database or
  competing artifact owner. `artifact_catalog.py` remains the locator authority.
* `checkpoint_inventory.py` records only metadata markers; use JAX/Orbax
  `jax_checkpoint.py` for full-state restore and existing checkpoint managers for
  storage. No pickle deserialization in Evolution or CI.
* `research_dashboard.py` and `experiment_analysis.py` analyze training loss and
  throughput. Those are not held-out quality measurements.
* `scripts/soup_checkpoints.py` already implements uniform, greedy, SLERP and
  task-vector variants; do not duplicate. Its greedy implementation currently
  passes apply_fn=None to validation and must be fixed before scientific use;
  its pickle input is trusted-local only. Its SLERP needs numerical testing
  (especially antiparallel/zero vectors).
* `compute_router.py` has LARGE_EVAL, explicit remote capability and confirmation.
  `providers/google_tpu.py` returns dispatch disabled even if allocation READY.
  Never bypass this restriction. Existing submission journals/budget policies
  govern any future evaluation job.
* Training Studio Phoenix is a client of the Python control plane. No UI or
  training API state machine changes in this PR; integration follows after
  validating metadata and evidence on real jobs.

## Contracts and phased status
1. Content-addressed descriptors: canonical JSON SHA256, existing snapshot
   digest, experiment, attempt, step, artifact digest from the existing catalog,
   dataset manifest, source commit, model config/tokenizer/tensor schema hashes,
   architecture, parameters, storage kind, declared expert categories, parent IDs
   and operation. Multiple parents permit a DAG; parent order records composition
   order. Existing snapshot verification via registry_reader is prerequisite.
   `bind` checks the digest and observed step, plus managed runtime source,
   tokenizer, model configuration and dataset. Inventory is **not** evidence of
   actual tensor integrity, and descriptor hashes alone cannot prove provenance.
2. Versioned evaluation protocol: benchmark, evaluator, hardware hashes and
   category objectives with normalized scores (0–100, larger is better), weights
   and critical minimums. Normalization, sample sets, splits, metric direction,
   uncertainty, seed and hardware conditions must be specified in the hashed
   evaluator/protocol assets by research staff. Never compare raw loss to scores.
   A report must bind a request, exact artifact, protocol, job receipt and target;
   independent operator-approved report digest required. Integrity, finite values
   and no critical regression are hard gates in addition to minimums.
3. Derive CQS, category champions (measured scores regardless of declared purpose),
   Pareto sets and complementary candidates. Cohorts isolate architecture, size,
   config, tokenizer, tensor schema, roots, artifact kind and evaluation backend.
   Protocol is common to the entire invocation. Ties use lexical immutable ID,
   never recency. Equal profiles are nondominated. A champion is not automatic
   promotion. Composition candidates are metadata hypotheses, not actual merges.
4. Planned: authenticate evaluation evidence against scheduler/provider receipts,
   automate safe registration from the existing publication service, add UI
   projection, enable approved remote evaluator adapters, and validate real models.
5. Planned: benchmark compositions with a separate held-out set, evaluate parent
   regressions and cost, record resulting artifact and provenance, and add explicit
   promotion and rollback decisions. No auto-promotion, weights or optimizer merge.

## Offline operator flow
Use a protected private workspace. From the existing registry reader, retrieve and
 validate a pinned snapshot; store only the returned manifest as snapshot.json.
A descriptor is reviewed against catalog and runtime evidence before it is
accepted. Commands from source root:

```bash
python3 -m services.training.evolution_cli bind descriptor.json snapshot.json
python3 -m services.training.evolution_cli plan descriptor.json protocol.json marenostrum5 --minutes 15 --devices 4 > request.json
python3 -m services.training.evolution_cli plan descriptor.json protocol.json google_tpu --minutes 15 --devices 8 > request-tpu.json
python3 -m services.training.evolution_cli rank records.json protocol.json evidence.json approved-digests.json snapshots.json
```

The rank input records.json is an array of descriptors; snapshots.json maps
snapshot digest to validated existing manifest. evidence.json maps checkpoint
ID to {"request": request-object, "report": report-object}. approved-digests.json
is a list of report digests independently established by an authorized reviewer
after verifying real artifact hashes, finite tensors, held-out benchmark outputs,
parent regressions and scheduler receipts. Do not use a digest list generated by an
untrusted report producer. No signatures are verified by the current prototype.
The resulting projection contains evaluated profiles, Pareto, champions and
candidate parents; missing evaluations remain explicitly unevaluated. Keep
private inputs and outputs out of public CI logs.

## Composition compatibility and experiments
| Method | Required preflight | Experiment |
|---|---|---|
| SLERP | Two compatible floating tensor trees, same single ancestor, config/tokenizer and dtype | Sweep t, compare endpoints and linear interpolation; handle zero and antiparallel norms |
| TIES | Exact common base weights and matching task-vector tensor schema | Trim deltas, resolve sign conflicts, evaluate density and scale |
| DARE | Exact common base and deterministic task-vector sparsification | Sweep drop rate, rescale surviving deltas, record seeds |
| LoRA | Same exact base and adapter target module mapping; rank/scaling conventions | Compose deltas, validate materialized weights, compare adapters alone |
| MoE | Compatible expert interfaces, hidden dimensions, layer positions and router/dispatch contract | Calibrate router, monitor expert load, latency and isolation |
| Distillation | Teacher/student representation alignment or text-level targets and compatible licenses | Evaluate teacher coverage, student held-out quality and cost |
Conservative metadata preflight currently proposes only SLERP/TIES/DARE, and
requires a common single root. Root is not proof of the exact common task-vector
base: resolve and inspect base weights before executing TIES/DARE. No adapter/MoE
or cross-architecture direct merge proposal is generated. For hybrid
Transformer–Mamba verify SSM state dimensions, discretization, projections,
normalization, MoE expert layout and tokenizer by inspecting tensor manifests.
Never combine optimizer states; a merged artifact starts a new optimizer unless
a separate, proven continuation protocol exists. Each child records parent IDs,
method and new artifact hash; future execution evidence must also record exact
coefficients, masks, randomness, licenses, and code commit.

## CI / delegated evaluation deployment
The source repo workflow runs CPU tests and mutation checks at the exact commit
without marketplace actions, secrets or GPU provisioning. It does not have access
to the private registry or real checkpoint bytes. A public PR cannot trigger
private evaluation, upload registry contents or run on a privileged worker.

Private registry deployment (not enabled in this PR):
* A push affecting reviewed snapshot/descriptors can run offline schema checks
  using pinned Evolution source and existing registry reader; only a separate
  authorized approval input can admit actual reports to ranking.
* A protected manually dispatched job creates request.json (or reads a reviewed
  request). Never run arbitrary PR code on an HPC/TPU-connected runner.
* An operator/approved worker consumes the request, checks artifact availability
  and digest through ArtifactCatalog, asks the existing compute router for
  LARGE_EVAL, validates budget and requires explicit approval before submission.
  For MN5 use existing SSH/SLURM and job receipts; for TPU only use the adapter
  after dispatch is implemented and explicitly enabled. Never dispatch from CI
  merely because a metadata request exists.
* Evaluation runs on the approved accelerator, with isolated held-out benchmark
  data; return small report and evidence references via the existing private
  publication mechanism or a reviewed sidecar. Approve its digest independently
  and run rank. Failed integrity gates block promotion.
* Existing public repository CI is intentionally separate from registry events.
  Access to the private registry, runner setup, actual evaluator and publication
  extension must be completed before per-checkpoint CI evaluation is operational.

The CPU workflow uses a hosted runner and public git fetch, not actions/checkout
or actions/setup-python. This avoids those action allowlist restrictions; runner
availability and org permissions still need confirmation.

## Reproducible verification
```bash
python3 -m unittest discover -s tests/evolution -v
python3 scripts/evolution_mutations.py
```

Targeted mutants exercise provenance, lineage, trust, integrity/numeric/regression
gates, minimum score, Pareto strictness, compatibility, and request binding.
These synthetic tests are not model benchmarks, fuzz coverage or accelerator tests.

## Phase 4a — identity and rejection audit
Within one ranking batch, a physical artifact digest may appear only once and a
logical observation (experiment, attempt, step, kind) may have only one descriptor.
Resolve repeated snapshots to one reviewed descriptor before ranking; do not
silently pick a winner. Different storage kinds remain distinct observations.
Rejected evaluated checkpoints now expose failed gate/minimum reasons and the
approved report digest, separately from unevaluated checkpoints. These are
metadata checks, not physical verification or scheduler attestation. No remote
submission or private registry publication is enabled by this change.

## Phase 4b — persistent local evolution history

The existing Studio SQLite database and ArtifactCatalog remain the storage and
locator authority. The opt-in EvolutionStore extension initializes three
metadata tables and an independent schema version in the **same database**.
It does not create a second checkpoint database, copy weights, or persist
private snapshot manifests. Registration validates the supplied pinned manifest
and catalog membership, then validates the complete ancestry in one SQLite
transaction. Repeated identical descriptors are idempotent. Local metadata is
append-only through the service; SQLite administrators remain trusted.

Explicit operator workflow (existing studio.db and reviewed inputs required):

```bash
python3 -m services.training.evolution_cli register studio.db records.json snapshots.json
python3 -m services.training.evolution_cli approve studio.db protocol.json request.json report.json APPROVED_REPORT_SHA256
python3 -m services.training.evolution_cli rank-stored studio.db protocol.json receipts.json snapshots.json
python3 -m services.training.evolution_cli history studio.db RANKING_SHA256
```

receipts.json is an explicit array of previously returned receipt IDs. Select
at most one approved evaluation per checkpoint for a ranking; repeated
evaluations are retained and cannot overwrite older evidence. Each ranking
stores the exact checkpoint set, selected receipts, protocol digest and
derived projection under its canonical content hash. Ranking never promotes
a checkpoint and historical rankings are not recomputed against new results.
The database must be protected by the same OS permissions as Studio.

Catalog membership does not prove that the bytes still exist or are intact.
The approved report digest must be independently sourced by a trusted
operator; the CLI does not authenticate the reviewer or scheduler. Imports
require prior registry_reader validation; the CLI does not fetch manifests.
No private publication, automatic evaluation dispatch, TPU allocation,
actual tensor verification or UI wiring is enabled in phase 4b. Those
remain separate acceptance gates. The 2,000-record lineage limit still applies.

## Phase 4c.1 — physical weight verification

The explicit verified ranking mode reuses catalog locators for locally mounted
single-file SafeTensors floating weights (F16, BF16, F32, F64). It streams bytes
in bounded chunks, verifies exact SHA-256 and catalog size, checks header
bounds, contiguous offsets, shape/dtype schema hash, scalar parameter count
and each floating-point exponent for NaN/Inf. The tensor schema identity for
this format is the Evolution canonical digest of a mapping from tensor name to
{"dtype": dtype, "shape": dimensions}; parameter count is the sum of tensor
element counts. No pickle loading, model allocation, or remote transfer.
The final path must not be a symlink; parent directories and catalog contents
are trusted operator configuration. The artifact should be immutable while
being evaluated. Verification checks file metadata before and after the read;
it is an observation at inspection time, not an indefinite integrity guarantee.

```bash
python3 -m services.training.evolution_cli rank-verified studio.db protocol.json receipts.json snapshots.json
```

The version 2 ranking stores exact verification records and blocked reasons
alongside its projection. A blocked artifact cannot contribute to champions,
Pareto or composition candidates even when the evaluator previously asserted
integrity and finiteness. Earlier version 1 rankings remain historical metadata
projections and are not verified or promotion authorizations. Physical reads
occur outside the SQLite write transaction; a changed descriptor set requires
retry. The CLI remains operator-only.

This phase intentionally rejects full-state Orbax directories, sharded
SafeTensors, adapter files and remote GCS objects rather than interpreting
them as verified single-file weights. The existing JAX restore implementation
must be used for a future full-state verification adapter. No independent
scheduler receipt authentication or real benchmark run is delivered here.

## Phase 4c.2a — native full-state worker contract

The native verifier runs only on a trusted, explicitly configured Python
worker with JAX and Orbax available. It uses the existing
`training.hpc.jax_checkpoint.restore_full_state` (not a second restorer),
a caller-supplied training state template, and independently established
expected training metadata (including the dataset manifest hash). The
catalog identifier for an Orbax directory is the canonical Evolution digest
of the complete relative regular-file inventory mapping paths to
`{size_bytes, sha256}`; size is the sum of all file lengths. Symlinks and
special entries fail closed. Use a protected, immutable checkpoint directory.
The worker recomputes identity across restoration; this does not defend
against a malicious local administrator who changes and reverts data between
reads.

The native parameter schema uses JAX tree path strings mapped to shape and
dtype. It verifies the complete restored parameter and optimizer tree shape,
dtype and structure against the trusted template, checks parameter count
and schema identity, all restored numeric leaves for finite values, and
the restored scalar integer step against the checkpoint descriptor. The
optimizer schema and expected metadata digest are recorded in the proof.
Single-process and fully addressable arrays only: multi-process restoration
requires a collective verification protocol not provided here.

To opt in from the trusted training worker, call the existing
`EvolutionStore.rank(spec, receipts, snapshots, verify_files=True,
native_contexts={checkpoint_id: (template, expected_metadata)})`.
The template is a live state object built by the approved training code, not
deserialized from a JSON input or dynamically imported via the CLI. Without
that context, native weights remain blocked. The public CLI deliberately
does not construct templates or execute an arbitrary model factory.

This phase's CPU tests double the native runtime and verify the adapter
contract, not an actual Orbax restore. Acceptance still requires a genuine
save/restore on an allocated worker and independent SLURM/TPU accounting.
No submit, scheduler receipt authentication, or multi-host execution is
enabled here.

## Phase 4c.2b — independent SLURM accounting gate

A trusted evaluation dispatcher/operator must first establish a reviewed
submission record and explicitly bind its digest and numeric scheduler ID
to a validated evaluation request. The job must be named
`capibara-eval-` followed by the full request SHA-256. A normal training job
name is not accepted. The binding is immutable and scoped to the configured
MareNostrum cluster; a scheduler ID cannot be rebound to a different request.
The digest of the reviewed dispatch is an operator trust input, not a
cryptographic signature or proof of scheduler allocation.

```bash
python3 -m services.training.evolution_cli bind-job studio.db protocol.json request.json JOB_ID REVIEWED_DISPATCH_SHA256
```

After independent report approval, the authorized controller calls
`EvolutionStore.attest_slurm(receipt_id, transport)` with its existing
configured SSH transport. This is intentionally not exposed to the public
CI or CLI: no connection parameters are taken from the report. The query
is read-only sacct with JobIDRaw, full JobName, State and ExitCode. One exact
matching row is required, with the expected request-derived name,
COMPLETED and 0:0. Empty, ambiguous, failed or mismatched results fail
closed. No database write lock spans the remote query. The observation
is timestamped and binds the reviewed dispatch, receipt and report digest.
One job may attest at most one report. This does not establish that the job
actually used particular tensors or benchmark code beyond the operator's
reviewed dispatch and independently approved report; that requires future
worker provenance and report authentication. The SSH transport must belong
to the configured cluster, and scheduler ID reuse across clusters is not
supported in one database.

```bash
python3 -m services.training.evolution_cli rank-attested studio.db protocol.json receipts.json snapshots.json
```

Version 3 rankings require both physical verification (as of the inspection)
and a recorded scheduler observation, and preserve the separate block
reasons. Version 1 metadata and version 2 physical-only rankings remain
available but are **not** scheduler-attested. Native templates continue to
be supplied only by trusted workers through the Python API.

Google TPU allocation preflight is still not an execution receipt and
`bind-job` rejects TPU requests. Actual provider dispatch, device usage
reconciliation, remote authentication and live scheduler acceptance remain
pending. No accelerator allocation, job dispatch, or promotion is enabled.

## Phase 5a — advisory scientific evaluation queue

EvaluationQueue adds a single metadata table to the existing Studio DB and
reuses EvolutionStore's transaction boundary and checkpoint identities.
A benchmark manifest is `{"version":1,"datasets":{category:dataset_sha256}}`.
The categories must exactly match the versioned protocol's objectives and
the canonical digest of the manifest must match the protocol's benchmark
hash. This pins identity, not dataset quality or license; reviewed benchmark
assets and staging evidence remain prerequisites. The recommendation function
sorts reviewed suites by declared expert-purpose overlap, not by estimated
accuracy. The operator chooses the protocol and priority (integer 0–100).
Identical requests are idempotent and conflicting metadata is rejected.

```bash
python3 -m services.training.evolution_cli queue-add studio.db protocol.json request.json manifest.json 50
python3 -m services.training.evolution_cli queue-list studio.db
python3 -m services.training.evolution_cli queue-cancel studio.db REQUEST_SHA256
```

The Python controller invokes `EvaluationQueue(store).plan(capabilities,
mn5_budget_view=existing_budget_view)`. It reuses Task.LARGE_EVAL and the
existing compute_router for every staged dataset, and BudgetView.snapshot
for the existing training budget. The advisory batch sorts by operator priority,
category overlap, least accelerator-minutes and immutable request ID. It
checks profile device geometry, node/walltime limits and subtracts each
plannable item's estimate from the *in-memory forecast* only. Unknown budgets,
legacy reservation gaps, already-over-budget observations, and any existing
unreconciled evaluation dispatch block planning; external evaluation jobs
are not yet included in the unified reservation journal. The budget view
can change after inspection; no planning result allocates, reserves, refunds
or authorizes anything. The planner is intentionally controller-only rather
than accepting caller-supplied "available budget" via the CLI.

Google TPU requests can be queued and retain estimated chip-minutes, but are
always blocked for execution planning pending the real provider adapter.
No implicit target fallback. Local cancellation is permanent for the exact
request and is prohibited once its external job is bound. Queue state is
derived from the existing evaluation dispatch and accounting evidence, so
there is no separate training state machine. ACCOUNTING_RECORDED describes
the scheduler observation, not scientific success or promotion.

Future work: shared reservation and dispatch lifecycle for LARGE_EVAL, live
benchmark worker, reconciliation of external dispatches against actual device
usage, failure/retry policy, and Training Studio UI. Current queue tests use
the actual pure compute router with synthetic budget/capability snapshots.

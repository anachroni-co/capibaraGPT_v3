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

### Runtime branch validation
Resume monotonicity is tested across distinct attempts so observation uniqueness
cannot mask a non-advancing resume. The CPU workflow also runs on the runtime
branch. No remote compute is dispatched.

## Phase 4.2a — physical file integrity
`verify_checkpoint_file` uses the existing ArtifactCatalog on the physical owner (local or GPFS), streams SHA-256 with a byte budget and rejects changed files, symlinks and size mismatches. Run only on trusted immutable operator-controlled paths; concurrent hostile directory replacement is outside this contract. The receipt is byte evidence only, not a trusted evaluation report, restore proof or finite tensor check. GCS objects and Orbax directory manifests require separate adapters; reuse training/hpc/jax_checkpoint.py for full-state restore. No remote jobs or catalog writes are performed.

## Phase 4.2b — manifest-bound restore contract
The catalog artifact is the SHA-256 of a JSON manifest `{version: 1, files: [{path, size_bytes, sha256}]}` (actual JSON keys quoted). `directory_inventory` builds the sorted file inventory on an operator-controlled immutable directory. Keep the manifest outside the checkpoint directory; register its actual byte digest and size in ArtifactCatalog. `verify_restore` checks the manifest, exact file inventory before and after the existing `training.hpc.jax_checkpoint.restore_full_state` call, and the restored step. Byte budget applies per inventory pass, so up to twice that budget is read plus the actual restore. Caller supplies trusted template and expected metadata and must arrange collective execution for multi-host Orbax. No automatic registration, promotion or submission. CPU tests mock the restore boundary; real JAX/Orbax and distributed restore remain required acceptance tests. Receipt is not independent evaluator approval or numerical finiteness evidence. GCS staging remains unsupported.

## Phase 4.2c — numerical inspection
`evolution_numeric.inspect_tensors` validates exact names, shapes, dtypes and element counts against a trusted schema, with a total element budget. It records NaN, Inf, zeros and finite extrema per tensor; no sampling. `inspect_restored_state` uses JAX tree paths for parameters, optimizer state and step, rejects non-fully-addressable arrays and copies bounded arrays to host. The scalar scan is a reference implementation, not optimized for billion-parameter models; integer extrema are approximate after float conversion. CPU tests exercise the array contract with synthetic fixtures, not real JAX. The receipt is not yet bound to an independently approved evaluation report or restore receipt; caller must not treat it as promotion authorization. Distributed reductions, real runtime tests and optimized chunked scanning remain gates.

## Phase 4.2d — strict runtime selection
Use `evolution_evidence.runtime_selection` for full-state runtime candidates. An independently supplied allowlist pins the canonical SHA-256 of the entire request/report/restore/numeric bundle. Receipt artifact, restored step, tensor schema digest and numerical counts/gates must agree with the checkpoint and report. This is content binding, not a digital signature or proof of execution; the approving operator must verify provenance and the actual evaluator. Legacy `evolution.selection` and CLI remain metadata-only previews and must not be used for runtime promotion. Weight-only/adapter evidence, trusted approval storage, CLI/UI routing and real distributed execution remain pending. No automatic promotion or remote dispatch.

## Phase 4.3a — local persistent registry
Instantiate `EvolutionRegistry` with the existing configured Studio SQLite path after ArtifactCatalog initialization. `register(record, snapshot)` accepts already validated registry snapshots (use registry_reader first) and requires a catalogued artifact; it checks complete ancestry in an immediate transaction and returns `(id, created)`. `plan` stores deterministic requests and protocol, with idempotent replay. `inventory` exports descriptors and snapshots for ranking. No physical proof, dispatch, polling, automatic observation ingestion, private publication or approval persistence is implied. The current lineage batch limit of 2000 applies to the whole journal; incremental scaling is a later gate. Do not initialize a separate database.

## Phase 4.3b — observation reconciliation
`evolution_ingest.reconcile` processes one already validated v2 monitor snapshot and trusted descriptors keyed by (attempt, step). Metadata markers without descriptors remain pending. A later snapshot of the same logical checkpoint preserves its original identity; changed descriptors fail closed. Optional evaluation settings persist idempotent plans, never dispatch. Parent descriptors must already be registered or precede children in the batch. Each registration and plan is independently committed; retry after partial failure is supported, not batch atomicity. Invoke serially per Studio database; concurrent reconciliation may require retry. Actual monitor hook, descriptor generation on the physical owner and private registry synchronization remain integration gates. No discovery from untrusted paths or fabricated tensor identities.

## Phase 4.3c — evidence journal
`EvidenceJournal` uses the existing Studio SQLite path. `receive` checks a registered request and structural bundle validity, without approval. `decide` appends an attributed approve/revoke event; `approved` revalidates active bundles and returns them keyed by content digest. `history` retains decisions across restarts. Only a trusted operator may invoke `decide`; actor text is not authentication. SQLite file access must be restricted; the append-only API is not a tamper-proof ledger against database administrators. Multiple approved evaluations for one checkpoint may coexist; explicit protocol/run selection before ranking is required. No automatic promotion, remote dispatch, or private publication. UI/CLI authorization and ranking integration remain pending.

## Phase 4.3d — reviewed private export
`export_evolution` builds a bounded deterministic summary per experiment from a consistent SQLite read transaction. Includes descriptors, evaluation scores/gates, bundle digests and approval/revocation sequence; excludes raw tensors, tensor names, scheduler IDs, operator names and free-text reasons. Cross-experiment parent IDs are references, not exported ancestor closure. `publish_evolution` recomputes the reviewed digest and uses existing GitHubRegistry destination verification, policy, content readback and create-only transport. Default is read-only reconciliation; creation requires explicit allow_create=True. Summaries are not full evidence bundles or remote approval authority; revocations require a new reviewed export. No actual private publication, durable outbox integration or automatic sync is performed in this phase. Existing SyncOutbox remains snapshot-only; extend its typed dispatch before enabling automated evolution publication. CI uses mocked transport, not real credentials.

## Phase 4.3e.1 — operator CLI
`python -m services.training.evolution_cli rank-registered STUDIO_DB PROTOCOL.json SELECTED.json` ranks the explicitly selected checkpoint-ID to bundle-digest mapping against active local journal approvals. Revoked or unapproved bundles fail closed; checkpoint and protocol identities must agree. Empty mapping selects no evidence. Legacy `rank` remains metadata preview only. This command is a local trusted-operator operation, not a promotion transaction: a later revocation invalidates the ranking for subsequent use; recheck before any composition or promotion. Registry and approval reads are separate snapshots, so concurrent writes require revalidation. Controller endpoints, authenticated operator UI, monitor hook and durable publication queue remain pending.

## Phase 4.3e.2 — authenticated controller projections
The production app factory injects `EvolutionView(store.path)` into the existing
FastAPI application after canonical SQLite initialization. No additional process,
database, token or heavyweight model dependency is required. Existing callers
that do not inject the view receive HTTP 409 for these routes. The existing
single-operator Bearer authentication covers both routes, including offline use.

| Route | Local contract |
|---|---|
| GET /evolution/checkpoints?limit=50&offset=0 | Versioned page (1–100 rows), identity, declared purpose, descriptor, roots and active approved bundle digest/protocol/target summaries. No raw snapshots, private artifact paths, actor text or scheduler receipts. |
| POST /evolution/rank | Body: exactly `protocol` (existing versioned protocol object) and `selected_bundles` (checkpoint SHA-256 to active bundle SHA-256 mapping). Up to 100 explicit selections. Response wraps strict ranking, including profiles, champions, Pareto, rejected, unevaluated and candidate pairs. |

An empty explicit mapping ranks no evidence. The view reuses the strict
registered ranking entry point and validates selection IDs and protocol; request
bodies cannot supply a database path, raw evidence, approval allowlists or
promotion flags. Authentication failure returns 401; invalid pagination,
protocol or selection returns 422; unavailable view returns 409 and database
failures return a redacted 503. Both successful responses explicitly deny
submission and promotion authorization. No approval/revoke/dispatch endpoints are
added, no remote calls are needed and no journal decisions are changed.
Reads across registry and approval journals are not a transactional promotion
snapshot: refresh and revalidate before any later action. Current lineage
capacity is 2000 records; the 100 selected-bundle HTTP cap bounds candidate
generation but does not enable chunked global Pareto ranking. Use the existing
trusted CLI for larger offline research batches.

Controller contract tests exercise real FastAPI routing and SQLite with the
production factory and simulated/no remote transport. The existing CPU workflow
installs the existing controller requirements (binary wheels only) in an isolated
CPython 3.12 venv from the hosted runner, then runs the
controller tests and targeted mutations. No marketplace actions or private
credentials are used. Real HPC/TPU evidence, monitor ingestion, Phoenix
integration and transactional promotion remain outstanding.

## Phase 4.3e.3 — checkpoint monitor and reviewed metadata intake

The existing authenticated `GET /experiments/{id}/checkpoints` now optionally
reconciles the exact marker inventory already fetched by that route with the
existing Studio SQLite database. This local observation side effect follows the
existing status-observation pattern; it makes no additional provider reads,
submissions, reservations, approvals, publications or model loads. A disabled
monitor leaves the previous response unchanged. A failed monitor is isolated
from the legacy inventory response (`status: rejected` or `unavailable`).
This is a hook on checkpoint consultation, **not an autonomous background
poller**: the current Phoenix client requests checkpoints through its existing
inspection action; periodic checkpoint polling and UI projection are subsequent
integration steps.

The server-side profile opts in with `"evolution_monitor": {}` (registration,
no evaluation plans). Optional deterministic planning uses the existing
protocol and request contract. The evaluation mapping has exactly four keys: `spec` (the existing validated
protocol JSON object, not a path or string), `target` (e.g. `marenostrum5`),
`max_minutes` (e.g. 10), and `devices` (e.g. 4). Both permitted planning targets are metadata-only;
no TPU or MN5 allocation is authorized.

Only an operator with trusted local filesystem/database access can stage a
reviewed descriptor through the existing offline CLI:

```bash
python -m services.training.evolution_cli stage-descriptor STUDIO_DB DESCRIPTOR.json
```

Use the canonical Studio DB configured in the profile. Descriptor fields are
those of the existing checkpoint contract **except snapshot**; the monitor
supplies the actual validated snapshot hash. The artifact digest must already be
catalogued (canonical owner/locator remains ArtifactCatalog), and the designated
attempt must have a confirmed scheduler receipt. The source of descriptor
metadata is the trusted operator/physical owner; no automatic digest, purpose,
tensor schema, architecture or parent inference from a filename or marker.
Staging is content-idempotent by observation and immutable on conflict; there is
no HTTP staging or approval endpoint. Corrections to conflicting staged metadata
require a separately reviewed migration. The inbox retains the reviewed
descriptor in the same SQLite database, not weights or artifact locations.

At observation time the monitor reuses the v2 export validator and
`evolution_ingest.reconcile`. A checkpoint with no reviewed descriptor or no
managed runtime v1.1 evidence remains pending with a reason. The actual
runtime's dataset, tokenizer, source and model-config digests must match; a
missing source revision or a non-clean source worktree remains pending.
Previously registered descriptors are replayable; later valid snapshots
preserve the first immutable checkpoint identity and deterministic request IDs.
For a recovered attempt, each monitored full-state descriptor must explicitly
resume from the registered full-state checkpoint at the exact recorded parent
attempt and recovery step. Missing registered parents remain pending; conflicting
lineage is rejected. Other recovery schemes remain unsupported by the monitor.

`POST /experiments/{id}/evolution/reconcile` explicitly backfills the existing
bounded v2 snapshot across confirmed attempts, respecting the online policy.
It accepts no descriptor, database path, protocol override or approval data
from the request. Unavailable checkpoint inventories are distinguished from
empty inventories. The legacy registry-export endpoint and canonical envelope
are unchanged. Both monitor routes return registration, replay, pending and
request IDs and prohibit submission/promotion. This is not physical integrity
or execution evidence.

The monitor serializes local reconciliation within one controller instance;
registration and request writes are separately idempotent transactions.
Retry after partial failure; multi-process writers and transactional promotion
remain future gates. Existing limits (100 observed markers per attempt, 2000
registered descriptors) remain applicable. Actual descriptor generation at the
physical owner, automated runtime ingestion, periodic polling, private
publication, real HPC/TPU evaluation and Phoenix visualization remain pending.
CPU validation uses real HTTP routing/SQLite and simulated provider, including
production factory wiring; no real accelerator, private registry or credentials.

## Phase 4.3e.4 — Phoenix LiveView operator projection

Training Studio's existing authenticated dashboard now includes an Evolution
Engine panel. It uses the existing server-side Bearer API client and single
asynchronous request slot (epoch checks prevent stale experiment responses).
The local inventory is paged in 50-row slices. The API returns canonical
protocol objects only for active approved bundle references visible on that
page, from the same evidence-journal read. No raw evaluator receipts or
attribution are exposed. A user explicitly selects at most one approved bundle
per checkpoint and one common protocol per comparison; refreshing or changing
the page clears selections/results. The HTTP service revalidates approvals and
protocols before returning a rank. The UI displays CQS and metric profiles,
category champions, Pareto IDs, rejected/unevaluated data and compatible
metadata-only composition candidates grouped by the controller's cohorts. It
does not recalculate ranks or authorize promotion.

The existing opt-in monitor timer runs at 15-second ticks, alternating three
metric requests and one checkpoint inventory request (approximately one
checkpoint consultation per minute when idle and connected). It skips busy
ticks, requires enabled connectivity and a confirmed job, stops on selection
or connection changes and uses the existing checkpoint route; no additional
remote polling process is created. The corresponding Evolution reconciliation
summary (including pending reasons) is displayed in the selected experiment.
An explicit historical reconciliation button uses the existing backfill API.
Background monitoring after LiveView disconnect, automatic descriptor creation,
actual evaluator execution and private registry publication are not enabled.

The Phoenix test workflow now runs on the experimental runtime branch and uses
the public Elixir 1.17.3/OTP 27 runtime image, direct exact-commit git fetch and
CPU-only dependencies, avoiding marketplace actions. Its synthetic Evolution
HTTP fixture stages catalogued descriptors to real SQLite, ingests simulated
runtime observations, records two synthetic approved bundles, and exercises
the real API through LiveView. The pure state mutation runner tests selection,
protocol isolation, response scope, authorization flags and polling cadence.
The runtime image is version-tagged, not digest-pinned; reproducible dependency
locking and real accelerator validation remain separate deployment gates.

## Phase 4.4a — delegated evaluation authorization and reservation

This phase establishes the trusted local dispatch boundary. It does **not**
install or enable an actual MN5 evaluator or allocate a Cloud TPU. The existing
MareNostrum provider submits training/recovery jobs only. Google TPU preflight
still reports allocation readiness separately from runtime readiness and has
dispatch disabled. Neither is silently repurposed as an evaluator.

`EvaluationDispatch` composes the existing SQLite EvolutionRegistry,
ArtifactCatalog, Connectivity, ExperimentRegistry, compute router,
ClusterConfig and TPUProfile. Its adapter protocol deliberately separates
read-only `inspect(plan)` and one-shot `submit(plan)`. No new HTTP endpoint,
daemon, GitHub secret, credential, accelerator dependency or automatic
scheduler call is installed. A deployment must inject a **trusted**
target-specific EvaluationAdapter; an unconfigured target fails closed.

1. `preview(request_id)` revalidates the stored checkpoint, snapshot, canonical
   request and protocol identities. Phase 4.4a permits only full-state
   checkpoints with nonempty catalogued physical artifacts. GPFS is required
   for MN5 and GCS for TPU; no implicit copying, fallback or ownership change.
   MN5 uses the existing four-GPUs-per-node policy and allocation limits. TPU
   must match the explicitly configured full device count. The immutable
   plan is canonical JSON with exact artifact locator, checkpoint identity,
   request, protocol and deployment profile digest. It is internal,
   not an API projection or authorization token.
2. The adapter's read-only inspect must independently verify actual staged
   artifact, benchmark, evaluator, runtime/hardware and allocation identities
   before returning a capability bound to the exact plan digest. The existing
   router verifies `Task.LARGE_EVAL` for the protocol's benchmark digest and
   the explicitly selected target. A matching digest is not a cryptographic
   attestation by itself: the adapter is trusted deployment code. Preview
   requires enabled connectivity and never reserves or submits.
3. `dispatch(request_id, expected_plan_digest, actor=..., reason=...)`
   requires an explicit reviewed digest and operator attribution. It repeats
   preflight, compares the full plan, then revalidates the local plan and
   connectivity in a single BEGIN IMMEDIATE transaction. A request can be
   claimed only once; an existing evidence bundle or unresolved same-target
   claim prevents re-execution. A new protocol/request identity is necessary
   for a new independent evaluation.
4. The durable `evolution_execution_claims` row records the plan, requested
   accelerator-minutes, actor, reason, timestamps and SUBMITTING state **before**
   invoking submit. MN5 reservations are included in the existing training and
   recovery cumulative GPU budget, so neither training nor evaluation can
   double-spend it. BudgetView reports the evaluation share separately;
   its total includes both. TPU chip-minutes have a separate cumulative
   ceiling (the full configured device count multiplied by minutes).
   Reservations are conservative commitments, not measured consumption.
5. The trusted adapter returns a target-matching JobRef; MN5 requires a numeric
   SLURM job ID and cannot reuse a training/recovery receipt. A receipt is
   recorded as SUBMITTED, never COMPLETED. Uncertain transport or receipt
   persistence leaves SUBMITTING and the full reservation; no retry or release
   is implemented until explicit reconciliation is designed. Local status only
   projects the reservation and acknowledgement, not actual scheduler health.
6. EvidenceJournal still requires independent operator approval. If a
   request has a dispatch record, receiving, approving or re-reading its
   bundle requires a confirmed receipt with the exact report job ID and
   target. Existing pre-dispatch manually reviewed evidence retains its
   previous semantics. The receipt is not proof of completion or verified
   accuracy, and the engine never approves or promotes from dispatch alone.

The CPU workflow runs dispatch unit tests and targeted safety mutations with
injected fake adapters and real SQLite (including concurrent claims, shared
budget, offline policy, TPU isolation, uncertainty and evidence binding).
It requires no private runner, Marketplace action or scheduler credentials.
Next gates: a real read-only MN5 evaluator preflight and deterministic runner,
scheduler reconciliation/completion and bounded result retrieval, actual
independent benchmark/restore evidence, followed by a TPU-specific runner
and hardware verification. No production dispatch until these gates pass.

### Cross-branch compatibility gate

The current main branch independently contains an advisory EvaluationQueue,
EvolutionStore external job bindings (`evolution_dispatches`) and scheduler
accounting observations. They are complementary, not a submission adapter.
Do not recreate that queue or scheduler attestation here. This branch stores
only pre-submission claims in the distinct `evolution_execution_claims` table.
The runtime registry checkpoint schema includes a snapshot column not present
in main's EvolutionStore schema. Dispatch initialization rejects an incompatible
registry before creating any journal; existing external binding rows block
dispatch until their commitments are reconciled. A reviewed migration and
API/CLI/schema reconciliation (including benchmark manifest dataset
capabilities, queue cancellation and scheduler accounting) is required before
consolidation. No automatic import, budget release, or merge into main.

## Phase 4.4b — canonical queue and reviewed offline migration

Audit pinned to main commit `27c491bf3da22ea8aeeec808cd1b77a82c20e1d5`
and runtime commit `dc93b68fe8c8c6bbfc31a4a7450def843267ed90`.
Both branches implement the same immutable checkpoint/protocol/request IDs
(their pure `evolution.py` files are identical). Main adds a v1 EvolutionStore
without the snapshot column, metadata reports/ranking history, advisory queue,
external scheduler bindings and observations. Runtime already has the
canonical snapshot-backed registry, independent physical evidence bundles,
approval/revocation, monitor, live API and shared execution reservations.

The advisory `EvaluationQueue` (main's validation, purpose-overlap
recommendation, priority and batch planning) is ported onto the runtime
registry. It uses the same queue table/payload and inserts the deterministic
request in the same SQLite transaction. Existing runtime requests have to
be explicitly queued with a benchmark manifest before dispatch; automated
monitor planning is not authorization. The manifest's category-to-dataset
digests must match the protocol's benchmark identity. Preflight requires
`Task.LARGE_EVAL` capability for **each** manifest dataset, not just the
manifest hash. Cancellation before reservation is permanent; cancellation
and a dispatch claim use the same local transaction boundary. Queue status
distinguishes local SUBMITTING/SUBMITTED, legacy binding/evidence, and
unapproved evidence. Preview remains advisory and uses the existing shared
budget, blocks unresolved external bindings or uncertain evaluation claims,
and leaves TPU evaluation planning disabled. Dispatch remains local,
explicit, adapter-injected and disabled in production by default.

Main's `evolution_scheduler.py` is reused unchanged: the MN5 plan includes
its canonical request-derived Slurm job name and validates the numeric
receipt. The same scheduler parser validates historical observations during
migration. No second scheduler parser/store is implemented. Live accounting
observation for runtime claims and completion-required evidence approval
remain a subsequent gate: SUBMITTED is not scheduler completion.

### Offline migration (no in-place upgrade)

Stop the old controller and keep an independently backed-up source database.
Supply the exact canonical v2 snapshots previously obtained from the registry,
as a JSON object mapping snapshot digest to manifest. Preview strictly
validates the v1 schema, artifact catalog links, snapshot contents, DAG,
request IDs, queue manifests, historical report hashes, binding IDs,
scheduler observations and ranking hashes. A SQLite consistent backup
includes committed WAL data; the review digest includes a logical dump of the
**whole** source, so any logical source change invalidates confirmation.

```bash
python -m services.training.evolution_cli migration-preview legacy.db snapshots.json
python -m services.training.evolution_cli migration-copy legacy.db runtime-copy.db snapshots.json --reviewed-digest REVIEW_SHA256
```

The source is opened in read-only mode; the copy is created in a private
temporary directory, migrated transactionally and linked atomically to a
**new** output filename without overwriting existing files. It retains all
training reservations, catalog entries and historical tables, adds the exact
snapshot column and canonical request records, marks the legacy schema v2
(to reject old writers), and resets connectivity to offline. No legacy
report, ranking or accounting record becomes an approved runtime bundle;
a legacy evidence request cannot be rerun under the same identity.
External evaluation binding rows remain intact and block evaluation,
training and recovery reservations until resource reconciliation; the
budget projection displays unknown remaining capacity. Do not start a new
controller against the copy until old controllers/workers are stopped and
all historical/in-flight jobs and deployment settings are independently
reconciled. The destination contains sensitive local metadata just as the
source does; keep it private. No weights, external services or credentials
are transferred by this operation.

Local queue operations (no network):
```bash
python -m services.training.evolution_cli queue-add runtime-copy.db protocol.json request.json manifest.json 50
python -m services.training.evolution_cli queue-list runtime-copy.db
python -m services.training.evolution_cli queue-cancel runtime-copy.db REQUEST_SHA256
```

The remaining independent main changes (`EvolutionStore`, historical
ranking CLI, integrity/Orbax verification and source-snapshot fix) are not
blindly duplicated or merged. Historical metadata is preserved without
claiming equivalence to runtime restore/numeric evidence. A subsequent
branch reconciliation must map the remaining main functions to the
runtime integrity/restore modules and connect the scheduler observation
to the confirmed runtime claim. Main is not modified, no migration is
run on a real Studio database and no real HPC/TPU job is dispatched.

## Phase 4.4c — terminal execution reconciliation (offline validation)

The managed runtime now separates scheduler acknowledgement, terminal accounting,
scientific evidence intake and independent approval. An operator must use an
explicitly configured, trusted MN5 transport (same cluster as the reviewed
deployment) and a scheduler ID obtained independently. The journal queries
one exact allocation row via read-only `sacct -X`, checking the full request
digest in the job name, job ID, terminal state, exit status, elapsed seconds
and aggregate allocated GPUs. Missing/ambiguous/live accounting does not
write anything. The older main accounting receipt format remains unchanged.

Trusted controller Python interface (not an HTTP endpoint):
```python
from services.training.evolution_execution import ExecutionJournal

# transport: existing trusted MN5 SSH transport, with correct deployment
# connectivity permission explicitly enabled; never evaluator/user report data.
journal = ExecutionJournal(runtime_db, transport)
proof = journal.reconcile(request_digest, scheduler_job_id,
                          actor=operator_identity, reason="Reviewed terminal accounting")
# Local read of the verified observation (no scheduler call).
observation = journal.status(request_digest)
```

A lost submit acknowledgement remains reserved and cannot be retried. After
the original submit operation has finished, explicit reconciliation may attach
a terminal job with the exact request name, provided it belongs to no training,
recovery or other evaluation. The receipt and proof are stored in the same
SQLite transaction, with identity and connectivity checked again after the
scheduler read. Repeated identical terminal observations are idempotent;
conflicting observations fail closed, never replace history. A failed
allocation is recorded but cannot be approved. No auto-retry, cancellation,
reservation refund, scheduler search or automatic promotion is introduced.

GPU allocation seconds are elapsed seconds times allocated GPUs, **not**
utilization, energy consumption, monetary billing or complete training
consumption. BudgetView exposes observed evaluation jobs, GPU seconds and
excess GPU minutes separately. Its cumulative charged budget includes the
full original reservation plus any observed excess (rounded up in minutes).
The compatible reserved_gpu_minutes field remains the conservative charge;
original_reserved_gpu_minutes and charged_gpu_minutes distinguish the two.
Shorter jobs never release reservations. Missing observation is not zero
consumption. The job must be COMPLETED with 0:0, the requested device count
and positive elapsed time within the reviewed maximum to qualify for review.

An acknowledged evaluator bundle can be received before accounting arrives,
but the controller will not approve or rank a managed bundle without matching
eligible completion. Previously approved managed bundles without a proof
fail closed during ranking; explicit revocation is still available.
Manual/legacy bundles with no managed claim retain their pre-existing contract
and are not represented as scheduler-attested. TPU allocation is not a
terminal execution proof; managed TPU promotion remains disabled.

No production adapter is configured by this phase. The new journal is a
trusted local Python boundary; no unauthenticated API, live UI control or
remote benchmark was added. Actual SLURM output on MN5 and multi-host TPU
execution must be verified with access restored. Historical external bindings
still require reviewed reconciliation; the draft branch remains separate from
main pending the conflict review. Future work: bind staging/evaluator runtime
identity to deployment-controlled transports, expose read-only operator status
through the existing controller and UI, and validate a real small HPC job
before enabling any real evaluation or checkpoint composition.

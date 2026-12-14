# ADR: CPU-only desktop and remote accelerator execution

Status: accepted design; staged implementation on feat/training-studio-hpc.

## Deployment boundaries
- Laptop: Tauri v2 shell, shared Phoenix LiveView UI, loopback FastAPI,
  SQLite/cache, bounded CPU workers. No CUDA/NCCL/libtpu or production model
  training installed. CPU JAX is optional for tiny tests only.
- MareNostrum 5: existing SSH/SLURM provider, GPU jobs and GPFS staging.
- Google Cloud TPU: future provider using verified TPU runtime/topology,
  staged GCS data, explicit allocation limits and separate TPU accounting.
  Audit training/tpu/tpu_v6e_trainer.py and other existing TPU modules first.
  Existing native HPC runner only supports cpu/gpu; do not assume TPU parity.
- Codespaces: ephemeral development/control workspace, not a persistent
  scheduler or authoritative database. Verify billing and BSC network policy.
- GitHub registry: separate private repository planned for sanitized scientific
  manifests, source SHA, data digest, attempt lineage, metrics summaries and
  artifact hashes. No credentials, raw datasets, private paths or large weights.

## Routing
Local CPU: ingestion, cleaning, exact dedup, tokenization, sharding, hashes,
validation and bounded unit tests. Remote accelerators: production pretraining,
fine-tuning, large evaluation, embeddings, semantic dedup and heavy quantization
(subject to provider compatibility). Remote CPU preprocessing is allowed only
when explicitly supported and data locality warrants it.
The pure compute_router policy filters enabled capabilities and staged datasets.
It never dispatches, provisions, silently changes a selected provider or
authorizes spending. TPU capability must not be enabled until validated.
Remote submissions require confirmation, durable budget reservation,
a unique experiment owner and reconciliation of ambiguous responses.
No automatic GPU-to-TPU checkpoint migration: validate scientific metadata,
runtime and sharding compatibility first.

## Local-first and secrets
SQLite is a local cache for remote jobs, not distributed consensus. One
authoritative controller per experiment; different installations cannot
independently submit the same experiment. Durable sync outbox and remote
receipts are required before offline synchronization. Store credentials in
OS credential store / SSH agent / approved cloud authentication; no secrets
in git, browser JS or dataset manifests. Tauri sidecars must be scoped,
authenticated and bound to loopback; verify native packaging per OS.

## Implementation order
1. Complete SLURM remote retry dispatch and reconciliation; pinned restore and
   budget reservation are foundations only.
2. Scientific registry schema and sanitized export, then private GitHub sync.
3. Audit TPU training code and implement bounded Google Cloud TPU provider.
4. CPU-only data worker, quotas, capability discovery and route integration.
5. Resumable dataset transfer and verified manifests (direct staging when allowed).
6. Tauri desktop, Codespaces devcontainer, offline sync, signed installers.
7. Model registry/dashboard and real MN5/TPU validation.

## Storage ownership and duplicate prevention
SQLite on the desktop is the operational authority for its owned experiments,
not a replica of GitHub. FastAPI is the sole database writer. Existing two
journals must be migrated deliberately into one local database; merely using
one filename does not make their separate transactions atomic.
Codespaces is a client of the authoritative controller (or read-only when
unreachable), not a second scheduler. A server deployment may own a distinct
allocation, but must never independently spend the same budget.

GitHub stores code, selected scientific manifests and compact results; no
SQLite dumps, datasets, raw logs or checkpoint payloads. Each dataset version
and checkpoint has one canonical physical owner (local filesystem, GPFS or
GCS). Other environments hold references/digests, not permanent replicas.
Temporary verified staging is allowed only when needed by a selected compute
provider; retention, cleanup, backups and recovery are explicit policies.
Do not delete an authoritative copy before verifying a migration.

A processing identity hashes input content, operation, implementation revision
and canonical parameters, independently of execution location. A durable
claim on the authoritative SQLite controller prevents parallel duplicate
processing. An unresolved claim blocks automatic fallback or rerun; explicit
reconciliation is required. A completed claim references the output digest.
The processing_ledger module is an internal foundation only: CPU workers,
remote dispatch, artifact location catalog and cross-controller ownership
enforcement are not wired yet. Intentional independent scientific replicates
must carry distinct parameters or replicate identifiers.

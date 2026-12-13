# Durable dataset operation queue
Authenticated operator enqueues stage or handoff, with explicit confirmation.
Run one queued task locally using CAPIBARA_TRAINING_PROFILE and
python -m services.training.dataset_worker. No automatic daemon yet.
The worker claims before network IO, and serializes tasks via SQLite.
RUNNING or UNCERTAIN blocks further worker claims until explicit operator
reconciliation is implemented; no automatic retry after crash. No deletion,
no browser paths, no GPU submission. This is a separate trusted local
process sharing the authoritative SQLite database, not another controller
or copy of the database. It may overlap API SSH monitoring; global
cross-process connection limits remain pending.

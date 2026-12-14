# Dataset lifecycle
DatasetLifecycle uses the existing SQLite catalog database. TRANSFERRING
is persisted before network IO, REMOTE_VERIFIED after receipt validation.
Explicit handoff rechecks the full remote bundle without uploading, then
updates canonical owner and handoff state in one SQLite transaction.
LOCAL_CLEANUP_PENDING retains the original local manifest and shards.
No deletion implemented. Interrupted transfer requires explicit confirmation
that the previous controller operation has stopped; no automatic retry
or lease expiry. Remote filesystem is assumed private and immutable under
operator control; SQLite cannot make remote verification atomic with local
commit. Dataset catalog resolver and runtime provenance still need wiring;
no automatic training authorization. No real HPC transfer performed.

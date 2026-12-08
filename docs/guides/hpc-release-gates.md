# Release gates
Production API startup requires total_gpu_minutes. Reservations charge the full
requested GPU walltime conservatively, including uncertain submissions; no
automatic refund. A dedicated registry is required per allocation. Legacy
unbudgeted submissions block new reservations until operator migration.
Submission history is append-only through the API, not tamper-proof storage.
Reconciliation repairs the API journal only when the provider already has a
durable scheduler acknowledgement. A lost sbatch response remains blocked.
Remote resume remains disabled: do not reset records, reuse checkpoint roots,
or bypass the single-attempt invariant. Multi-attempt lineage and verified
restore require further implementation.

Before real submission: resolve CI, compile Phoenix, run Python CPU tests,
validate exact resume, confirm BSC account/partition/QoS/authentication and
site-approved runtime, stage immutable data/code, confirm quota and budget,
run collective smoke on one node then two, test a small training run and
checkpoint restore, review measured GPU consumption. No site credentials
or actual allocation are embedded in this repository.

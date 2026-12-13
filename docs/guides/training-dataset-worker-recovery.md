# Local worker recovery
POSIX flock serializes worker and recovery commands on the canonical local
database path. It is an advisory lock, not a distributed lock, and does not
prove that an orphaned SSH child or remote process has terminated.
Reconcile a committed lifecycle receipt without repeating network IO:
python -m services.training.dataset_worker --reconcile-committed TASK_ID
Resume interrupted staging only after checking earlier remote work stopped:
python -m services.training.dataset_worker --resume-interrupted TASK_ID --confirm-remote-stopped
Existing partial or conflicting remote files remain blocked. No automatic
retry, deletion, or recovery of an uncertain handoff without a committed
receipt. The lock is POSIX only; Windows and supervisor daemon integration
remain pending. API monitoring and worker still do not share an SSH quota.

# Attempt lineage foundation
ExperimentStore migrates existing SUBMITTING and SUBMITTED records to attempt 1.
New initial claims and scheduler receipts update the experiment and attempt in
one SQLite transaction. Scheduler observations persist the last known state;
terminal observations are not overwritten. Internal prepare_retry creates at
most one PREPARED successor of the latest interrupted attempt, with a pinned
parent number and checkpoint step. It copies the scientific specification.
The read-only /experiments/{id}/attempts endpoint exposes lineage.

This is not remote resume. PREPARED does not certify checkpoint integrity,
and no API route or provider method submits these successors. The original
provider journal remains single-attempt, and existing experiment job_id
remains the initial receipt. Future work must migrate the provider journal,
reserve budget for each attempt, stage distinct output directories, verify
checkpoint metadata and dataset fingerprint, and recheck actual terminal
scheduler state before submission. Terminal observations alone are not a
guarantee against scheduler requeue. No user-facing retry route is enabled.

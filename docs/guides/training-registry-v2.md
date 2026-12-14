# Scientific Manifest v2
V1 exports, canonical bytes and existing queue entries are unchanged. V2 adds
attempt-specific stored runtime observations and bounded remote metric,
checkpoint and allocation-accounting snapshots. Missing/unavailable values
are null; an empty list means no parsed observations in the window. Checkpoint
inventory is not verification. GPU-hours are allocated, not utilization.
The GET registry-export-v2 and POST registry-queue-v2 endpoints read remote
snapshots sequentially (operator initiated, potentially slow). Queueing is
explicit and does not publish to GitHub. Both versions use the same outbox and
private publisher with version-aware validation and canonical alias handling.
No raw logs or artifact payloads are exported. No complete metric history,
independent attestation, TPU-specific accounting, or real GitHub publication
is claimed. Registry v2 currently uses the existing MN5 experiment contract.

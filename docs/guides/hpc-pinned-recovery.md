# Pinned recovery preparation
The native runner accepts a server-side restore_checkpoint path, separate
from checkpoint_dir. It verifies exact metadata and restored step before
training, and requires a fresh output directory. Legacy --resume is unchanged.
The restore path is excluded from compatibility metadata so the scientific
configuration and dataset fingerprint must still match. No copying or
overwriting of the parent checkpoint is performed.

RecoveryPlan derives the source and successor paths from trusted deployment
configuration and requires an interrupted scheduler observation. The registry
can reserve the first successor (attempt 2) against the shared GPU-minute
budget in a serialized transaction. This reservation is deliberately internal:
no endpoint or provider invokes it, and no new scheduler job is submitted.
It does not prove that the scheduler cannot requeue the parent, that the
checkpoint is intact, or that its storage is immutable. A future dispatch
implementation must obtain fresh authoritative scheduler/accounting evidence,
validate the registered parent and staged checkpoint, enforce no requeue,
persist the successor scheduler receipt, and reconcile failures across both
journals. Until then remote_resume_enabled remains false.

# SLURM allocation reconciliation
Fix compound SELECT ordering in BudgetView. Final accounting is an immutable
local observation bound to a reserved job and attempt, using exact registered
job status and sacct allocation data. Terminal state agreement and exit-code
presence required. Allocation seconds are integer GPU-seconds, not utilization,
billing, or BSC official allocation balance. Discrepancies are reported; no
reservation refund or budget mutation occurs. A later changed observation
requires manual review. No protection against external administrator requeue
is claimed; release requires stronger evidence and official allocation policy.
Operator can reconcile terminal attempts asynchronously in Studio.

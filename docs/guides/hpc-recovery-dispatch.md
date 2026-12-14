# Internal SLURM recovery dispatch
Attempt 2 can be staged via the internal provider method. It requires a
confirmed parent receipt, current scontrol evidence of an interrupted job
with Requeue=0, matching sacct observation, checkpoint marker, and cumulative
budget reservation. Initial and successor submissions request --no-requeue.
A second controller check precedes staging. This cannot prevent an external
administrator manually requeuing a job; deployment must enforce single owner
and no external requeue. Purged controller records fail closed.
Successor receipts and paths are distinct; an uncertain sbatch response
retains its reservation and is not retried. Reconciliation only returns
durably recorded receipts. Actual Orbax restoration validates content on
the compute node, not on the login node. Checkpoint marker is not a full
integrity check. API dispatch and cross-journal reconciliation remain disabled,
as do attempts beyond 2. Test transport is simulated; no BSC allocation used.

# HPC query coordination
One coordinator per FastAPI app process shares identical in-flight reads and
caches successful log, checkpoint, accounting and provenance reads for three
seconds (64 entries). Status, health and preflight share in-flight requests
only. Two reader slots and one separate critical slot bound simultaneous
provider operations; the reserved slot is not strict scheduling priority.
Submit, cancel, recovery and fresh reconciliation are never cached or
coalesced. Critical operations invalidate read caches before and after.
Already-running reads can finish and return their historical observation but
cannot repopulate an invalidated cache. New reads during critical operations
fail closed. No persistent log copies or new infrastructure. This is not a
distributed lock; deploy a single API worker/controller. Provider-internal
SSH commands remain sequential; client timeout does not cancel server work.
No real HPC connection performed.

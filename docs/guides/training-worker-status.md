# Local worker status
Authenticated GET /workers/status exposes queue counts and up to 100 unresolved
task IDs per queue, with no paths or document contents. Phoenix displays this
local snapshot offline. RUNNING is a persisted claim, not observed process
liveness. No retries, remote calls, task mutations or automatic reconciliation.
Existing explicit dataset reconciliation CLI remains authoritative; CPU
reconciliation and supervisor liveness integration remain pending.

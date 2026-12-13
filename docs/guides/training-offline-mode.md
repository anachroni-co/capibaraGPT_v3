# Offline operation
Production controllers default to remote disabled in the shared SQLite policy.
An explicit authenticated API change permits remote operations. Permission
is not a connectivity test. No network request is performed to detect internet.
Local CPU preparation, catalog, experiment drafts, historical local records,
and reviewed snapshot queueing remain available. Remote monitoring, SLURM
commands, fresh scientific snapshots and dataset transfers are gated.
Existing SSH operations are not interrupted; a policy change during a
multi-command operation may leave an uncertain journal requiring recovery.
Dataset requests may be queued offline; enabling permission permits existing
explicitly queued transfers, never automatic SLURM submissions.
Unresolved local tasks still block the dispatcher. Manual legacy tools and
GitHub publisher are outside this policy; no OS-level network isolation.
A reconnection requires operator permission and explicit health/preflight.
Linux only for the initial desktop release; macOS/Windows remain deferred.

Phoenix exposes an explicit connection authorization panel. Enabling requires confirmation; disabling stops polling and invalidates outstanding UI results. The operator may request the existing HPC preflight after enabling. No automatic health check or job submission. Other sessions may have stale display state; API policy remains authoritative.

# Nonblocking HPC monitor
LiveView start_async now handles metrics, log windows, checkpoint inventory,
accounting, scientific preview and evidence reads/ingestion. One remote
request slot per LiveView session prevents overlapping polling and manual
requests. The slot is retained until completion even after selection changes;
epoch invalidation discards stale results, including when a different
experiment is selected or recovery clears the monitor. Polling remains every
15 seconds, skipping busy ticks. Errors stop metric polling and preserve
previous values with an error indication. Queue confirmation remains a short
local operation; submit/cancel/recover/status/catalog and comparison still
use synchronous requests. This is not a global cross-session request lock
or a cancellation mechanism for server-side SSH. API timeout still 45s.
No new services, storage copies or TPU functionality.

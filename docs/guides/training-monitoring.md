# Training Studio monitoring

Authenticated endpoints expose cluster SSH/tool health, bounded stdout/stderr
snapshots, and the latest 500 valid training metric points. The provider reads
only the registered experiment/job log files; remote reads are capped at
256 KiB and raw API output at 64 KiB. No arbitrary paths are accepted.
The UI polls metrics for the selected job every 15 seconds only when enabled.
Polling stops on errors or selection change. It is not a streaming transport.

Perplexity is exp(next-token cross entropy), not held-out evaluation.
Tokens/s per GPU is aggregate throughput divided by requested GPUs, not
device telemetry. No actual GPU utilization, GPU-hour accounting, anomaly
detection, checkpoint browsing or cross-experiment comparison is implemented.
Logs may contain sensitive training information; access is single-operator
only. Snapshot history may be truncated. Do not treat empty logs as success.

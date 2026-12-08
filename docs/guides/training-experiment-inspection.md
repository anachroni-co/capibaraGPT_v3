# Advanced experiment inspection

Read-only checkpoint inventory lists up to 100 metadata markers. It does not
verify Orbax restore or certify integrity. Accounting reads the parent job
record from sacct; allocated GPU-hours = ElapsedRaw * AllocTRES gres/gpu / 3600.
Missing accounting or GPU count remains unknown. This is not GPU utilization,
EuroHPC billing, or total allocation balance.

Comparison accepts 2–4 registered experiments and returns recent log snapshots
and specifications. Diagnostic flags compare the last five points with the
preceding fifteen, using conservative median thresholds; they are heuristic,
not proof of divergence, and never stop or resubmit jobs. Different datasets,
steps and configurations may invalidate direct loss comparisons.

Remote resume is intentionally not exposed yet. The current submission
journals enforce one attempt per experiment. A resume design must retain
immutable attempt history, require a terminal scheduler state, pin a verified
checkpoint and dataset/config identity, enforce resource limits, and reconcile
ambiguous submissions. Do not reset the journal or reuse job IDs.

Model registry/export, historical metric storage, physical device telemetry,
and end-to-end testing remain pending.

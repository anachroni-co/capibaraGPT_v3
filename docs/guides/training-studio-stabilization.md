# Training Studio stabilization — initial audit

Both CI workflows completed with startup_failure and zero jobs; root cause
unconfirmed. No tests have run in GitHub Actions. Changes address lazy optional
imports before JAX initialization, explicit local GPU IDs for one task per node,
Phoenix session loading and stale submission display, and squeue fallback.
The checkpoint test now compares a continuous and restored optimizer step.
These changes require regression tests, particularly the public package exports.
No remote allocations were requested.

Remaining gates: resolve CI startup, compile Phoenix, validate CPU tests,
validate multihost GPU visibility and Orbax, implement immutable attempt
history/reconciliation before remote resume, enforce total allocation budgets,
review authentication and data staging, then run one-node and multi-node smoke
tests. No claim of production readiness.

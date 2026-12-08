# Training API — private MVP

Install the API dependencies in an isolated environment:
`pip install -r requirements-training-api.txt`.

Set CAPIBARA_TRAINING_TOKEN to a randomly generated high-entropy secret and
CAPIBARA_TRAINING_PROFILE to an administrator-owned JSON file containing
cluster (ClusterConfig fields), ssh_alias, submission_db, experiment_db,
and datasets (catalog ID to staged absolute path). Use durable private
database directories. Launch from repository root:

```bash
uvicorn services.training.app:app_factory --factory --host 127.0.0.1 --port 8890
```

All endpoints require Authorization: Bearer TOKEN, including /schema.
Phoenix must hold the token server-side, never in browser JavaScript.
This is a single trusted operator/service account, NOT multi-tenant RBAC.
Do not expose directly on the internet. Use TLS and upstream authentication,
authorization, rate limits and audit logging before wider deployment.
Dataset IDs and allocation limits are server controlled; total allocation
budget and concurrent job limits are not yet enforced.

Creation does not submit a job. Submission is explicit and atomically claimed;
uncertain results require operator reconciliation before any retry. The two
SQLite journals do not form a distributed transaction. No automatic resume,
metrics streaming, SSH health probe, or reconciliation endpoint exists yet.
Tests use a fake provider and do not contact MareNostrum.

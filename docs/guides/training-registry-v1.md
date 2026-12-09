# Capibara Training Registry v1
The authenticated registry-export endpoint returns a deterministic scientific
control-plane manifest and SHA-256 digest. The digest is an integrity checksum,
not a signature or proof of execution. Export includes experiment specification,
provider and attempt lineage. It excludes remote paths, arbitrary metadata,
credentials, raw logs, datasets and weights. Catalog IDs and numeric scheduler
IDs remain potentially private; use a private registry and review before export.
Source evidence is optional and explicitly unverified; the API does not invent
a source revision or dataset digest. Capture these from the actual compute
runtime before marking future provenance as verified.
Metric, checkpoint and accounting schemas are foundations only; runtime
collection and export of those fields are not yet wired. No GitHub writes occur.
Next: capture immutable runtime provenance, append content-addressed snapshots
to a private registry through a durable outbox, handle conflicts without force
pushes, then connect model cards and a research dashboard.

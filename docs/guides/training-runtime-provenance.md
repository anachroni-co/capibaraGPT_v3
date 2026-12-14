# Runtime provenance v1
The native JAX HPC runner emits a single compact JSON provenance record on
rank zero, before model initialization, after comparing dataset and runtime
fingerprints across ranks. It reuses the existing selected token shard digest;
no second dataset scan is introduced by this module. Git SHA and clean/dirty
status are observed locally; unavailable git evidence is null. A dirty tree
is not identified by SHA alone. Runtime packages, Python version, device
kinds/counts and effective run parameters are recorded without private paths.
Model configuration is hashed from the existing repr (not a stable cross-version
serialization). jaxlib version is not a standalone XLA build identifier.
Tokenizer digest, full checkpoint hashes and independent attestation are not
yet available. Records are observations, not proof of execution or completion.
The existing stdout stream is used; registry ingestion and durable capture
before log rotation remain pending. TPU integration is not yet implemented.

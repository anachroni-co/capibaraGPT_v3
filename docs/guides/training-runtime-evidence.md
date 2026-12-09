# Runtime evidence ingestion
Authenticated operator explicitly requests an attempt-specific observation.
Provider reads at most 256 KiB from the start of the registered job stdout.
Strict schema, record and runtime digests, confirmed job identity and effective
MN5 specification are checked. One immutable observation per attempt is stored
in the existing local database; identical records are idempotent. No full logs
or dataset bytes are persisted. Missing evidence is reported as null. This is
observed provenance, not attestation; a compromised runtime can forge it.
The existing v1 registry manifest and outbox format remain unchanged for
backward compatibility; versioned export of per-attempt evidence, metrics
and accounting is next. Startup logs larger than the read window may hide
evidence; dedicated durable runtime receipts remain future work.

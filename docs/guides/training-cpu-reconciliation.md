# CPU receipt reconciliation
New CPU requests pin document and model SHA-256 identities. Changed bytes
produce a different request identity. Before processing, input bytes are
checked against the queued pins. Existing pre-pin tasks are not eligible
for automatic receipt recovery.
The operator can reconcile an unresolved task only when both completed
ProcessingLedger receipts exist and their canonical local artifacts and
manifest/shards verify. No normalization or encoding is rerun. Missing,
partial, corrupt or migrated GPFS results remain blocked for manual review.
The installed SentencePiece version must match the receipt's operation key.
The endpoint performs local integrity reads synchronously, potentially slow
for large bundles. Same-user filesystem races remain possible; this is
not an atomic filesystem snapshot. No deletion or retry of CLAIMED work.

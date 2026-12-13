# Managed dataset selection
Set managed_dataset_root in the trusted deployment JSON to opt into strict
catalog mode. Only GPFS ownership with completed handoff and matching root
is selectable; legacy configured paths remain supported when not enabled.
The experiment configuration pins the manifest SHA-256. At runtime the
existing shard hash scan checks every declared shard, including short ones,
rejects extras and checks model vocabulary and sizes. The tokenizer digest
is a declaration bound to the verified manifest, not proof of independently
observed tokenizer bytes (tokenizer need not be transferred for training).
Existing selected-shard fingerprint remains unchanged for checkpoint
compatibility; the pinned manifest is added to managed checkpoint metadata.
No new full shard scan beyond the existing runtime fingerprint pass.
Runtime record v1 remains compatible; manifest identity is pinned in job
configuration but not yet explicitly emitted in the scientific runtime record.
No real HPC execution; no GUI transfer wiring or cleanup.

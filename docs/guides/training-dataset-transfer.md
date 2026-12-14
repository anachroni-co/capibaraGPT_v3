# Dataset transfer staging
Explicit operator-side service only, not wired to API/UI. Validate local
manifest and shards, stream binary files through system OpenSSH exclusive
creation, reuse existing exact files, verify remote inventory and all hashes.
The manifest is uploaded last. No overwrite, automatic deletion or owner
migration. Interrupted partial files fail closed and need manual review;
concurrent staging may fail safely, not resume byte ranges. Trusted GPFS
root must already exist and be private to the controller. No claim of
remote filesystem atomicity or real BSC transfer. Local ownership remains
until a later durable handoff protocol. The tokenizer compatibility check
uses numeric special IDs for core tokens because existing SentencePiece
models may use default <s> and </s> names.

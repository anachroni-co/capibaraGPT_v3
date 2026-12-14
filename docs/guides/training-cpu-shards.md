# CPU shard preparation
Uses the existing Capibara special-token layout and native SentencePiece CPU
library, with an explicit pretrained model (no fallback and no retraining).
Install sentencepiece==0.2.1 alongside NumPy. The operation identity includes
model bytes SHA-256, library version, corpus digest, shard size and model
vocabulary. Fixed-size int32 buffers produce native .npy shards; document
encoding is bounded by the maximum JSONL record size, not constant memory
within a document. The canonical manifest lists exact names, hashes, sizes and
token counts. Reuse verifies manifest and shards, without retokenizing.
Only the manifest is catalogued as the dataset bundle reference; its members
are described by the manifest. No automatic transfer or deletion. Failed
claims retain staged data for explicit reconciliation. Runtime provenance
integration must independently verify the manifest and selected shard
fingerprint before claiming tokenizer identity. No desktop/UI wiring yet.

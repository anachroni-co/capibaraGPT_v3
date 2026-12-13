# Local CPU pipeline: first stage
Explicit UTF-8 files only, bounded per document (64 MiB by default).
Inspect inputs, compute an operation identity, claim once in ProcessingLedger,
normalize NFC and newlines, strip surrounding whitespace and deduplicate exact
normalized documents. Output is a derived JSONL artifact, not a second raw
dataset copy. Catalog and ledger use the same local SQLite. Repeated completed
operations reuse the catalog locator. Input integrity is rechecked before
processing; this intentional second read is verification, not duplicate
normalization. Incomplete claims or equivalent outputs owned elsewhere require
manual reconciliation; no automatic deletion or retry. Filesystem publication
and DB completion are not atomic together. Trusted local paths only; no web
endpoint yet. POSIX local path support; Windows integration pending.
Tokenization and shard generation will reuse prepare_corpus.py after adapting
its failure and memory behavior. No GPU dependencies or remote work.

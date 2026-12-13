# CPU preparation operator interface
Configure cpu_preparation in trusted deployment JSON with documents and models
maps of immutable operator-approved IDs to absolute local files, corpus_root,
implementation_sha, and top-level local_shard_root. IDs must be versioned by
the operator when their bytes change: request deduplication uses IDs and
revision, while the actual processing ledger uses content hashes. No browser
paths, upload, recursive discovery or GPU dependencies. Run one task with
python -m services.training.cpu_worker. A task records the corpus and dataset
digests. Uncertain tasks block new execution; recovery remains manual.
The shared POSIX worker lock serializes CPU preparation and transfer workers.
Tauri native picker and supervisor are subsequent work. No real HPC jobs.

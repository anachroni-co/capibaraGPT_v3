# Local shard cleanup
Configure local_shard_root as the trusted dedicated derived dataset directory.
Preview with python -m services.training.dataset_worker --preview-cleanup SHA256.
After reviewing the inventory, run --cleanup SHA256 --confirm-cleanup.
Only exact declared shard files in the managed operation directory are removed.
The local manifest is retained as small recovery evidence, not a second dataset.
Recheck GPFS ownership, full remote inventory and hashes before deleting.
No recursive deletion, original document removal, or tokenizer removal.
A partial cleanup can resume after another verification. SQLite cannot roll
back file deletion; the state remains pending if interrupted. Requires trusted
private immutable directories and exclusive controller access; external
filesystem mutation and power-loss durability are not fully protected.
No real remote operation performed. POSIX only, no GUI cleanup yet.

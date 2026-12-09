# Offline migration and scientific outbox
Stop all controllers and take consistent SQLite backups first. Run:
    python -m services.training.migrate_database --experiments OLD_EXP.db --submissions OLD_SUB.db --destination studio.db --controllers-stopped
Only the exact current legacy schemas are supported. Originals are read-only;
destination must not exist. Counts, integrity and selected receipt invariants
are checked. Unresolved claims remain unresolved. Review the migrated database
and then configure studio_db; never run both old and new controllers.
The operator flag is an acknowledgement, not automatic process detection.
Shared transactions for submission and reservation are still pending.

SyncOutbox stores only schema-v1 manifests, canonical SHA-256, state and
verified remote receipt fields. Identical manifests deduplicate. Claims are
transactional; PUBLISHING survives a crash and is not automatically retried.
A future publisher must read the exact remote content and verify its digest
and commit before calling confirm. No HTTP/GitHub access or automatic API
enqueue exists yet. The local queue holds compact publication payloads;
after successful publication a future retention policy may retain just
receipts. No database or bulk artifacts are uploaded.

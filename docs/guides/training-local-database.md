# Local database and artifact ownership
New deployments configure studio_db as the sole local SQLite path. The app
factory refuses legacy split paths rather than creating a fresh budget journal.
Existing databases must be migrated offline after stopping all controllers,
making consistent SQLite backups and validating every receipt and reservation.
A migration utility is not implemented yet; no originals are deleted.
WAL is enabled for local filesystems only. Separate store and registry methods
still use separate transactions: shared storage is not atomic submission.
The artifact catalog stores one canonical owner per SHA-256 digest and unique
owner/locator pairs, not bytes. Registration is an internal trusted operation;
hashing, physical existence checks, verified moves and processing completion
integration remain future work. GitHub is not an allowed bulk payload owner.
Never export local locators or SQLite database files to GitHub.

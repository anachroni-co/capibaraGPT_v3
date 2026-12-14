# HPC budget view
Read-only projection of existing SQLite reservation tables, with a consistent
read transaction. No new accounting tables. Initial and recovery reservations
are cumulative; no automatic refunds. Local available budget is configured
limit minus reservations, not the BSC allocation balance. Legacy unaccounted
jobs suppress the available estimate. Actual consumption remains null until
official accounting is reconciled. The estimator is advisory; AtomicJournal
still checks the budget at submission. UI updates manually, shows first 50
reservations, and does not create resources. CI fixture is simulated and
does not exercise actual reservation writes through HTTP.

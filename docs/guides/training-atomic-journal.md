# Atomic local submission journal
Production app factory uses one SQLite database and AtomicJournal. Initial and
recovery claims pair attempt creation and budget reservation in one BEGIN
IMMEDIATE transaction; confirmed receipts update both journals atomically.
No SSH, scheduler or cloud network I/O occurs while a database transaction is
held. External submission cannot be atomic with SQLite: lost responses retain
the reservation and block repeats. Legacy separate-journal APIs remain for
existing tests and reconciliation; production recovery remains disabled.
Preflight failure before reservation leaves the experiment unchanged.
The atomic journal is single-controller only; no distributed ownership guarantee.

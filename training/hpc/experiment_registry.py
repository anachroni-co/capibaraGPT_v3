"""Durable submission journal. One attempt per experiment, fail closed."""
import sqlite3
from contextlib import closing


class ExperimentRegistry:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS submissions (
                experiment_id TEXT PRIMARY KEY, state TEXT NOT NULL,
                job_id TEXT UNIQUE)""")

    def reserve(self, experiment_id):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO submissions VALUES (?, 'SUBMITTING', NULL)", (experiment_id,))

    def record(self, experiment_id, ident):
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute("UPDATE submissions SET state='SUBMITTED', job_id=? "
                                "WHERE experiment_id=? AND state='SUBMITTING'", (ident, experiment_id))
            if cursor.rowcount != 1:
                raise RuntimeError("Missing pending submission")

    def owns(self, ident):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT 1 FROM submissions WHERE job_id=? AND state='SUBMITTED'",
                              (ident,)).fetchone() is not None

    def experiment_for_job(self, ident):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT experiment_id FROM submissions WHERE job_id=? AND state='SUBMITTED'",
                             (ident,)).fetchone()
        if row is None:
            raise ValueError("Unregistered job")
        return row[0]

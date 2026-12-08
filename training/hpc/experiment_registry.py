"""Durable submission journal; reserve resources before remote side effects."""
import sqlite3
from contextlib import closing


class ExperimentRegistry:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS submissions (
                experiment_id TEXT PRIMARY KEY, state TEXT NOT NULL,
                job_id TEXT UNIQUE)""")
            db.execute("""CREATE TABLE IF NOT EXISTS reservations (
                experiment_id TEXT PRIMARY KEY, gpu_minutes INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS submission_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL,
                event TEXT NOT NULL, job_id TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def reserve(self, experiment_id, gpu_minutes=0, budget=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if type(gpu_minutes) is not int or gpu_minutes < 0:
                raise ValueError("Invalid resource reservation")
            if budget is not None:
                if type(budget) is not int or budget < 1:
                    raise ValueError("Invalid allocation budget")
                legacy = db.execute("SELECT COUNT(*) FROM submissions WHERE experiment_id NOT IN (SELECT experiment_id FROM reservations)").fetchone()[0]
                if legacy:
                    raise ValueError("Legacy jobs require budget reconciliation")
                used = db.execute("SELECT COALESCE(SUM(gpu_minutes), 0) FROM reservations").fetchone()[0]
                if used + gpu_minutes > budget:
                    raise ValueError("Cumulative reservation budget exceeded")
            db.execute("INSERT INTO submissions VALUES (?, 'SUBMITTING', NULL)", (experiment_id,))
            db.execute("INSERT INTO reservations VALUES (?, ?)", (experiment_id, gpu_minutes))
            db.execute("INSERT INTO submission_events(experiment_id,event) VALUES (?, 'RESERVED')", (experiment_id,))

    def record(self, experiment_id, ident):
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute("UPDATE submissions SET state='SUBMITTED', job_id=? "
                                "WHERE experiment_id=? AND state='SUBMITTING'", (ident, experiment_id))
            if cursor.rowcount != 1:
                raise RuntimeError("Missing pending submission")
            db.execute("INSERT INTO submission_events(experiment_id,event,job_id) VALUES (?, 'CONFIRMED', ?)", (experiment_id, ident))

    def confirmed_job(self, experiment_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT job_id FROM submissions WHERE experiment_id=? AND state='SUBMITTED'", (experiment_id,)).fetchone()
        return row[0] if row else None

    def history(self, experiment_id):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT seq,event,job_id,created_at FROM submission_events WHERE experiment_id=? ORDER BY seq", (experiment_id,)).fetchall()
        return [dict(zip(("seq","event","job_id","created_at"), row)) for row in rows]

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

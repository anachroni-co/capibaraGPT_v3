"""Durable submission journal; reserve resources before remote side effects."""
import sqlite3
import json
from dataclasses import asdict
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
            db.execute("""CREATE TABLE IF NOT EXISTS recovery_reservations (
                experiment_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                parent_job_id TEXT NOT NULL, checkpoint_step INTEGER NOT NULL,
                gpu_minutes INTEGER NOT NULL, configuration TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (experiment_id, attempt))""")
            db.execute("""CREATE TABLE IF NOT EXISTS recovery_receipts (
                experiment_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                job_id TEXT NOT NULL UNIQUE, PRIMARY KEY(experiment_id, attempt))""")

    def reserve(self, experiment_id, gpu_minutes=0, budget=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self.reserve_in_transaction(db, experiment_id, gpu_minutes, budget)

    def reserve_in_transaction(self, db, experiment_id, gpu_minutes, budget):
        if type(gpu_minutes) is not int or gpu_minutes < 0:
            raise ValueError("Invalid resource reservation")
        if self._legacy_evaluation_count(db):
            raise ValueError("External evaluation bindings require budget reconciliation")
        if budget is not None:
            if type(budget) is not int or budget < 1:
                raise ValueError("Invalid allocation budget")
            legacy = db.execute("SELECT COUNT(*) FROM submissions WHERE experiment_id NOT IN (SELECT experiment_id FROM reservations)").fetchone()[0]
            if legacy:
                raise ValueError("Legacy jobs require budget reconciliation")
            used = self._used(db)
            if used + gpu_minutes > budget:
                raise ValueError("Cumulative reservation budget exceeded")
        db.execute("INSERT INTO submissions VALUES (?, 'SUBMITTING', NULL)", (experiment_id,))
        db.execute("INSERT INTO reservations VALUES (?, ?)", (experiment_id, gpu_minutes))
        db.execute("INSERT INTO submission_events(experiment_id,event) VALUES (?, 'RESERVED')", (experiment_id,))

    def record(self, experiment_id, ident):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self.record_in_transaction(db, experiment_id, ident)

    def record_in_transaction(self, db, experiment_id, ident):
        if (db.execute("SELECT 1 FROM recovery_receipts WHERE job_id=?", (ident,)).fetchone()
                or self._evaluation_owns(db, ident)):
            raise ValueError("Scheduler job already registered")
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
                              (ident,)).fetchone() is not None or db.execute("SELECT 1 FROM recovery_receipts WHERE job_id=?", (ident,)).fetchone() is not None

    def experiment_for_job(self, ident):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT experiment_id FROM submissions WHERE job_id=? AND state='SUBMITTED'",
                             (ident,)).fetchone()
            if row is None:
                row = db.execute("SELECT experiment_id FROM recovery_receipts WHERE job_id=?", (ident,)).fetchone()
        if row is None:
            raise ValueError("Unregistered job")
        return row[0]

    @staticmethod
    def _legacy_evaluation_count(db):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_dispatches'").fetchone():
            return 0
        return db.execute("SELECT COUNT(*) FROM evolution_dispatches").fetchone()[0]

    @staticmethod
    def _has_evaluations(db):
        return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_execution_claims'").fetchone() is not None

    @classmethod
    def _evaluation_owns(cls, db, ident):
        return cls._has_evaluations(db) and db.execute(
            "SELECT 1 FROM evolution_execution_claims WHERE target='marenostrum5' AND job_id=?", (ident,)).fetchone() is not None

    @classmethod
    def _evaluation_used(cls, db, pending=False):
        if not cls._has_evaluations(db):
            return 0
        query = "SELECT COALESCE(SUM(accelerator_minutes),0) FROM evolution_execution_claims WHERE target='marenostrum5'"
        if pending:
            query += " AND state='SUBMITTING'"
        return db.execute(query).fetchone()[0]

    @staticmethod
    def _evaluation_observed(db):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_execution_observations'").fetchone():
            return 0, 0, 0
        return db.execute("""SELECT COUNT(*),COALESCE(SUM(allocated_gpu_seconds),0),
            COALESCE(SUM(excess_gpu_minutes),0) FROM evolution_execution_observations""").fetchone()

    @classmethod
    def _used(cls, db):
        return cls._evaluation_used(db) + sum(db.execute(f"SELECT COALESCE(SUM(gpu_minutes),0) FROM {table}").fetchone()[0]
                   for table in ("reservations", "recovery_reservations")) + cls._evaluation_observed(db)[2]

    def reserve_recovery(self, plan, budget):
        """Reserve a successor conservatively. Does not authorize submission.
        Only attempt 2 can currently be linked to a confirmed legacy receipt.
        """
        if type(budget) is not int or budget < 1:
            raise ValueError("Explicit positive budget required")
        if plan.attempt != 2 or plan.parent_attempt != 1 or type(plan.gpu_minutes) is not int or plan.gpu_minutes < 1:
            raise ValueError("Recovery reservation requires a first-attempt receipt")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.reserve_recovery_in_transaction(db, plan, budget)

    def reserve_recovery_in_transaction(self, db, plan, budget):
        if type(budget) is not int or budget < 1:
            raise ValueError("Explicit positive budget required")
        if plan.attempt != 2 or plan.parent_attempt != 1 or type(plan.gpu_minutes) is not int or plan.gpu_minutes < 1:
            raise ValueError("Recovery reservation requires a first-attempt receipt")
        row = db.execute("SELECT job_id,state FROM submissions WHERE experiment_id=?",
                         (plan.experiment_id,)).fetchone()
        if row != (plan.parent_job_id, "SUBMITTED"):
            raise ValueError("Unconfirmed parent receipt")
        legacy = db.execute("SELECT COUNT(*) FROM submissions WHERE experiment_id NOT IN (SELECT experiment_id FROM reservations)").fetchone()[0]
        if legacy:
            raise ValueError("Legacy jobs require budget reconciliation")
        if db.execute("SELECT 1 FROM recovery_reservations WHERE experiment_id=? AND attempt=?",
                      (plan.experiment_id,plan.attempt)).fetchone():
            raise ValueError("Recovery already reserved")
        if self._legacy_evaluation_count(db):
            raise ValueError("External evaluation bindings require budget reconciliation")
        if self._used(db) + plan.gpu_minutes > budget:
            raise ValueError("Cumulative reservation budget exceeded")
        db.execute("""INSERT INTO recovery_reservations
            (experiment_id,attempt,parent_job_id,checkpoint_step,gpu_minutes,configuration)
            VALUES (?,?,?,?,?,?)""",
            (plan.experiment_id,plan.attempt,plan.parent_job_id,plan.checkpoint_step,
             plan.gpu_minutes,json.dumps(asdict(plan.configuration),sort_keys=True)))
        db.execute("INSERT INTO submission_events(experiment_id,event,job_id) VALUES (?, 'RECOVERY_RESERVED', ?)",
                   (plan.experiment_id,plan.parent_job_id))

    def record_recovery(self, experiment_id, attempt, ident):
        from .remote.slurm_client import job_id
        job_id(ident)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self.record_recovery_in_transaction(db, experiment_id, attempt, ident)

    def record_recovery_in_transaction(self, db, experiment_id, attempt, ident):
        from .remote.slurm_client import job_id
        job_id(ident)
        if not db.execute("SELECT 1 FROM recovery_reservations WHERE experiment_id=? AND attempt=?",
                          (experiment_id, attempt)).fetchone():
            raise ValueError("Missing recovery reservation")
        if (db.execute("SELECT 1 FROM submissions WHERE job_id=?", (ident,)).fetchone()
                or self._evaluation_owns(db, ident)):
            raise ValueError("Scheduler job already registered")
        db.execute("INSERT INTO recovery_receipts VALUES (?,?,?)", (experiment_id, attempt, ident))
        db.execute("INSERT INTO submission_events(experiment_id,event,job_id) VALUES (?, 'RECOVERY_CONFIRMED', ?)",
                   (experiment_id, ident))

    def confirmed_recovery(self, experiment_id, attempt):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT job_id FROM recovery_receipts WHERE experiment_id=? AND attempt=?",
                             (experiment_id, attempt)).fetchone()
            return row[0] if row else None

    def attempt_for_job(self, ident):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT attempt FROM recovery_receipts WHERE job_id=?", (ident,)).fetchone()
            if row:
                return row[0]
            if db.execute("SELECT 1 FROM submissions WHERE job_id=?", (ident,)).fetchone():
                return 1
            raise ValueError("Unregistered job")

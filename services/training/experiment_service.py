"""Persistent experiment definitions and atomic submission claims."""
import sqlite3
import json
from contextlib import closing
from uuid import uuid4


class ExperimentStore:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, specification TEXT NOT NULL,
                state TEXT NOT NULL, job_id TEXT UNIQUE)""")
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                experiment_id TEXT NOT NULL, number INTEGER NOT NULL,
                specification TEXT NOT NULL, state TEXT NOT NULL,
                job_id TEXT UNIQUE, parent_number INTEGER,
                checkpoint_step INTEGER, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (experiment_id, number))""")
            db.execute("""INSERT OR IGNORE INTO attempts
                (experiment_id, number, specification, state, job_id)
                SELECT id, 1, specification, state, job_id FROM experiments
                WHERE state IN ('SUBMITTING', 'SUBMITTED')""")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_active_attempt
                ON attempts(experiment_id) WHERE state IN
                ('PREPARED', 'SUBMITTING', 'SUBMITTED', 'PENDING', 'RUNNING', 'UNKNOWN')""")

    def create(self, specification):
        ident = uuid4().hex
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO experiments VALUES (?, ?, 'DRAFT', NULL)",
                       (ident, json.dumps(specification, sort_keys=True)))
        return self.get(ident)

    @staticmethod
    def _row(row):
        return {"id": row[0], "specification": json.loads(row[1]),
                "state": row[2], "job_id": row[3]}

    def get(self, ident):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT * FROM experiments WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise KeyError(ident)
        return self._row(row)

    def list(self, limit, offset):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT * FROM experiments ORDER BY rowid DESC LIMIT ? OFFSET ?",
                              (limit, offset)).fetchall()
        return [self._row(row) for row in rows]

    def claim(self, ident):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute("UPDATE experiments SET state='SUBMITTING' WHERE id=? AND state='DRAFT'",
                                 (ident,)).rowcount
            if changed:
                db.execute("""INSERT INTO attempts(experiment_id,number,specification,state)
                    SELECT id,1,specification,'SUBMITTING' FROM experiments WHERE id=?""", (ident,))
            return changed == 1

    def submitted(self, ident, job_id):
        with closing(sqlite3.connect(self.path)) as db, db:
            if db.execute("UPDATE experiments SET state='SUBMITTED', job_id=? WHERE id=? AND state='SUBMITTING'",
                          (job_id, ident)).rowcount != 1:
                raise RuntimeError("Missing submission claim")
            if db.execute("""UPDATE attempts SET state='SUBMITTED',job_id=?
                    WHERE experiment_id=? AND number=1 AND state='SUBMITTING'""",
                    (job_id, ident)).rowcount != 1:
                raise RuntimeError("Missing initial attempt")

    def attempts(self, ident):
        self.get(ident)
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM attempts WHERE experiment_id=? ORDER BY number", (ident,)).fetchall()
        return [dict(row) | {"specification": json.loads(row["specification"])} for row in rows]

    def observe(self, ident, job_id, state):
        """Persist scheduler observations; never change a terminal attempt."""
        allowed = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED",
                   "TIMEOUT", "PREEMPTED", "UNKNOWN"}
        if state not in allowed:
            raise ValueError("Invalid scheduler state")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""UPDATE attempts SET state=? WHERE experiment_id=? AND job_id=?
                AND state IN ('SUBMITTED','PENDING','RUNNING','UNKNOWN')""",
                (state, ident, job_id))

    def prepare_retry(self, ident, parent_number, checkpoint_step):
        """Internal lineage primitive only: no scheduler side effects or restore verification.
        Caller must independently verify a checkpoint before real submission.
        """
        if type(parent_number) is not int or parent_number < 1:
            raise ValueError("Invalid parent attempt")
        if type(checkpoint_step) is not int or checkpoint_step < 1:
            raise ValueError("Invalid checkpoint step")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT number,specification,state FROM attempts
                WHERE experiment_id=? ORDER BY number DESC LIMIT 1""", (ident,)).fetchone()
            if row is None or row[0] != parent_number or row[2] not in (
                    "FAILED","CANCELLED","TIMEOUT","PREEMPTED"):
                raise ValueError("Latest attempt must be confirmed interrupted")
            number = parent_number + 1
            db.execute("""INSERT INTO attempts
                (experiment_id,number,specification,state,parent_number,checkpoint_step)
                VALUES (?,?,?,'PREPARED',?,?)""",
                (ident,number,row[1],parent_number,checkpoint_step))
        return number

    def claim_recovery(self, ident, checkpoint_step):
        """Atomically create and claim the sole supported successor."""
        if type(checkpoint_step) is not int or checkpoint_step < 1:
            raise ValueError("Invalid checkpoint")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT number,specification,state,job_id FROM attempts
                WHERE experiment_id=? ORDER BY number DESC LIMIT 1""", (ident,)).fetchone()
            if row is None or row[0] != 1 or not row[3] or row[2] not in (
                    "FAILED","CANCELLED","TIMEOUT","PREEMPTED"):
                raise ValueError("First attempt must be confirmed interrupted")
            if checkpoint_step >= json.loads(row[1])["max_steps"]:
                raise ValueError("Checkpoint exceeds target")
            db.execute("""INSERT INTO attempts
                (experiment_id,number,specification,state,parent_number,checkpoint_step)
                VALUES (?,2,?,'SUBMITTING',1,?)""", (ident,row[1],checkpoint_step))

    def recovery_submitted(self, ident, job_id):
        """Persist receipt idempotently; keep original experiment receipt immutable."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,job_id FROM attempts WHERE experiment_id=? AND number=2",
                             (ident,)).fetchone()
            if row and row[1] == job_id:
                return
            if row != ("SUBMITTING", None):
                raise ValueError("Conflicting recovery receipt")
            db.execute("UPDATE attempts SET state='SUBMITTED',job_id=? WHERE experiment_id=? AND number=2",
                       (job_id,ident))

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
            return db.execute("UPDATE experiments SET state='SUBMITTING' WHERE id=? AND state='DRAFT'",
                              (ident,)).rowcount == 1

    def submitted(self, ident, job_id):
        with closing(sqlite3.connect(self.path)) as db, db:
            if db.execute("UPDATE experiments SET state='SUBMITTED', job_id=? WHERE id=? AND state='SUBMITTING'",
                          (job_id, ident)).rowcount != 1:
                raise RuntimeError("Missing submission claim")

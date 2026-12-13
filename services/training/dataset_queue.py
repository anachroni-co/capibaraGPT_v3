"""Persistent local transfer queue. One explicit worker invocation at a time."""
import re
import sqlite3
from contextlib import closing


class DatasetQueue:
    def __init__(self,lifecycle):
        self.lifecycle=lifecycle
        self.path=lifecycle.path
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS dataset_tasks (
                id INTEGER PRIMARY KEY, digest TEXT NOT NULL, action TEXT NOT NULL,
                state TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT)""")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS dataset_task_active
                ON dataset_tasks(digest) WHERE state IN ('QUEUED','RUNNING','UNCERTAIN')""")

    def enqueue(self,digest,action):
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest) or action not in ("stage","handoff"):
            raise ValueError("Invalid dataset operation")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("""SELECT a.owner,a.locator,h.state FROM artifacts a
                LEFT JOIN dataset_handoffs h ON a.sha256=h.digest WHERE a.sha256=?""",(digest,)).fetchone()
            expected=None if action=="stage" else "REMOTE_VERIFIED"
            if not row or row[0]!="local" or not row[1].endswith("/dataset-manifest.json") or row[2]!=expected:
                raise ValueError("Dataset state does not permit operation")
            try:
                ident=db.execute("INSERT INTO dataset_tasks(digest,action,state) VALUES (?,?,'QUEUED')",(digest,action)).lastrowid
            except sqlite3.IntegrityError:
                raise ValueError("Existing active operation") from None
        return ident

    def list(self,limit=50,offset=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("SELECT id,digest,action,state,created_at,finished_at FROM dataset_tasks ORDER BY id DESC LIMIT ? OFFSET ?",(limit,offset)).fetchall()
        return [dict(zip(("id","digest","action","state","created_at","finished_at"),r)) for r in rows]

    def run_one(self):
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM dataset_tasks WHERE state IN ('RUNNING','UNCERTAIN') LIMIT 1").fetchone():
                raise ValueError("Previous worker operation requires completion or reconciliation")
            row=db.execute("SELECT id,digest,action FROM dataset_tasks WHERE state='QUEUED' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            ident,digest,action=row
            db.execute("UPDATE dataset_tasks SET state='RUNNING' WHERE id=?",(ident,))
        try:
            result=getattr(self.lifecycle,action)(digest)
            expected="REMOTE_VERIFIED" if action=="stage" else "LOCAL_CLEANUP_PENDING"
            if result["state"]!=expected:
                raise ValueError("Unexpected lifecycle result")
        except Exception:
            self._finish(ident,"UNCERTAIN")
            raise
        self._finish(ident,"COMPLETED")
        return ident

    def _finish(self,ident,state):
        with closing(sqlite3.connect(self.path)) as db,db:
            if db.execute("UPDATE dataset_tasks SET state=?,finished_at=CURRENT_TIMESTAMP WHERE id=? AND state='RUNNING'",(state,ident)).rowcount!=1:
                raise ValueError("Task state changed")

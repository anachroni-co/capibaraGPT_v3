"""Persistent local transfer queue. One explicit worker invocation at a time."""
import re
import sqlite3
from contextlib import closing
from .worker_lock import worker_lock


class DatasetQueue:
    def __init__(self,lifecycle):
        self.lifecycle=lifecycle
        self.path=lifecycle.path
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS dataset_tasks (
                id INTEGER PRIMARY KEY, digest TEXT NOT NULL, action TEXT NOT NULL,
                state TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS dataset_resume_requests (
                task_id INTEGER PRIMARY KEY, requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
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
        with worker_lock(self.path):
            return self._run_one()

    def _run_one(self):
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

    def reconcile_committed(self,ident):
        """Recover only a committed lifecycle receipt. No network or retry."""
        with worker_lock(self.path),closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("""SELECT t.digest,t.action,t.state,h.state,h.source,h.destination,a.owner,a.locator
                FROM dataset_tasks t JOIN dataset_handoffs h ON t.digest=h.digest
                JOIN artifacts a ON t.digest=a.sha256 WHERE t.id=?""",(ident,)).fetchone()
            if not row or row[2] not in ("RUNNING","UNCERTAIN"):
                raise ValueError("No uncertain task with lifecycle receipt")
            digest,action,state,phase,source,destination,owner,locator=row
            if destination!=f"{self.lifecycle.transfer.root}/{digest}/dataset-manifest.json":
                raise ValueError("Destination profile changed")
            valid=(action=="stage" and phase=="REMOTE_VERIFIED" and owner=="local" and locator==source) or (
                action=="handoff" and phase=="LOCAL_CLEANUP_PENDING" and owner=="gpfs" and locator==destination)
            if not valid:
                raise ValueError("No matching committed lifecycle receipt")
            db.execute("DELETE FROM dataset_resume_requests WHERE task_id=?",(ident,))
            db.execute("UPDATE dataset_tasks SET state='COMPLETED',finished_at=CURRENT_TIMESTAMP WHERE id=?",(ident,))
            return ident

    def resume_interrupted(self,ident,*,remote_stopped=False):
        """Explicit operator acknowledgement required, never infer remote exit."""
        if remote_stopped is not True:
            raise ValueError("Confirm earlier remote transfer has stopped")
        with worker_lock(self.path):
            return self._resume_interrupted(ident,remote_stopped=remote_stopped)

    def _resume_interrupted(self,ident,*,remote_stopped=False):
        if remote_stopped is not True:
            raise ValueError("Explicit confirmation required")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("""SELECT t.digest,t.action,t.state,h.state
                FROM dataset_tasks t LEFT JOIN dataset_handoffs h ON t.digest=h.digest WHERE t.id=?""",(ident,)).fetchone()
            if not row or row[1]!="stage" or row[2] not in ("RUNNING","UNCERTAIN") or row[3]!="TRANSFERRING":
                raise ValueError("Only interrupted staging can be resumed")
            db.execute("DELETE FROM dataset_resume_requests WHERE task_id=?",(ident,))
            db.execute("UPDATE dataset_tasks SET state='RUNNING',finished_at=NULL WHERE id=?",(ident,))
        try:
            result=self.lifecycle.reconcile(row[0],controller_stopped=True)
            if result["state"]!="REMOTE_VERIFIED":
                raise ValueError("Unexpected reconciliation result")
        except Exception:
            self._finish(ident,"UNCERTAIN")
            raise
        self._finish(ident,"COMPLETED")
        return ident

    def request_resume(self,ident,*,remote_stopped=False):
        if remote_stopped is not True:
            raise ValueError("Confirm earlier remote transfer has stopped")
        with worker_lock(self.path),closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("""SELECT t.action,t.state,h.state,h.destination,t.digest
                FROM dataset_tasks t JOIN dataset_handoffs h ON t.digest=h.digest WHERE t.id=?""",(ident,)).fetchone()
            if not row or row[0]!="stage" or row[1] not in ("RUNNING","UNCERTAIN") or row[2]!="TRANSFERRING" or row[3]!=f"{self.lifecycle.transfer.root}/{row[4]}/dataset-manifest.json":
                raise ValueError("Interrupted staging required")
            db.execute("INSERT OR IGNORE INTO dataset_resume_requests(task_id) VALUES (?)",(ident,))
            return ident

    def dispatch_resume(self,policy):
        """Consume explicit authorization exactly once; never retry implicitly."""
        with worker_lock(self.path):
            policy.require()
            with closing(sqlite3.connect(self.path)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                row=db.execute("SELECT task_id FROM dataset_resume_requests ORDER BY task_id LIMIT 1").fetchone()
                if not row:
                    return None
                ident=row[0]
                db.execute("DELETE FROM dataset_resume_requests WHERE task_id=?",(ident,))
            return self._resume_interrupted(ident,remote_stopped=True)

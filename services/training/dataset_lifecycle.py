"""Durable dataset handoff; network checks outside SQLite transactions."""
import sqlite3
from contextlib import closing
from pathlib import Path
import re


class DatasetLifecycle:
    def __init__(self,catalog,transfer):
        self.catalog=catalog
        self.transfer=transfer
        self.path=catalog.path
        if transfer.catalog is not catalog:
            raise ValueError("Shared catalog required")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS dataset_handoffs (
                digest TEXT PRIMARY KEY, source TEXT NOT NULL, destination TEXT NOT NULL,
                state TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def get(self,digest):
        with closing(sqlite3.connect(self.path)) as db:
            row=db.execute("SELECT digest,source,destination,state,updated_at FROM dataset_handoffs WHERE digest=?",(digest,)).fetchone()
        return dict(zip(("digest","source","destination","state","updated_at"),row)) if row else None

    def list(self,limit=50,offset=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("""SELECT a.sha256,a.owner,COALESCE(h.state,'LOCAL')
                FROM artifacts a LEFT JOIN dataset_handoffs h ON a.sha256=h.digest
                WHERE a.locator LIKE '%/dataset-manifest.json'
                ORDER BY a.sha256 LIMIT ? OFFSET ?""",(limit,offset)).fetchall()
        return [dict(zip(("digest","owner","state"),row)) for row in rows]

    def stage(self,digest):
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
            raise ValueError("Invalid dataset identity")
        destination=f"{self.transfer.root}/{digest}/dataset-manifest.json"
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT owner,locator FROM artifacts WHERE sha256=?",(digest,)).fetchone()
            if not row or row[0]!="local":
                raise ValueError("Local canonical dataset required")
            old=db.execute("SELECT source,destination,state FROM dataset_handoffs WHERE digest=?",(digest,)).fetchone()
            if old:
                raise ValueError("Existing handoff; reconcile explicitly")
            db.execute("INSERT INTO dataset_handoffs(digest,source,destination,state) VALUES (?,?,?,'TRANSFERRING')",(digest,row[1],destination))
        return self._finish_stage(digest)

    def _finish_stage(self,digest):
        row=self.get(digest)
        receipt=self.transfer.stage(digest)
        if receipt.get("verified") is not True or receipt.get("manifest_sha256")!=digest or receipt.get("remote_manifest")!=row["destination"]:
            raise ValueError("Invalid transfer receipt")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("UPDATE dataset_handoffs SET state='REMOTE_VERIFIED',updated_at=CURRENT_TIMESTAMP WHERE digest=? AND state='TRANSFERRING'",(digest,)).rowcount!=1:
                raise ValueError("Handoff changed")
        return self.get(digest)

    def reconcile(self,digest,*,controller_stopped=False):
        # Caller must establish exclusive control, not merely assume a timeout
        # means the previous SSH process stopped.
        if controller_stopped is not True:
            raise ValueError("Confirm previous transfer stopped")
        row=self.get(digest)
        if not row or row["state"]!="TRANSFERRING":
            raise ValueError("No interrupted transfer")
        if row["destination"]!=f"{self.transfer.root}/{digest}/dataset-manifest.json":
            raise ValueError("Destination profile changed")
        return self._finish_stage(digest)

    def handoff(self,digest):
        row=self.get(digest)
        if not row or row["state"]!="REMOTE_VERIFIED":
            raise ValueError("Verified staging required")
        if row["destination"]!=f"{self.transfer.root}/{digest}/dataset-manifest.json":
            raise ValueError("Destination profile changed")
        receipt=self.transfer.stage(digest,verify_only=True)
        if receipt.get("verified") is not True or receipt.get("manifest_sha256")!=digest or receipt.get("remote_manifest")!=row["destination"]:
            raise ValueError("Invalid verification receipt")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("UPDATE artifacts SET owner='gpfs',locator=? WHERE sha256=? AND owner='local' AND locator=?",
                          (row["destination"],digest,row["source"])).rowcount!=1:
                raise ValueError("Canonical ownership changed")
            if db.execute("UPDATE dataset_handoffs SET state='LOCAL_CLEANUP_PENDING',updated_at=CURRENT_TIMESTAMP WHERE digest=? AND state='REMOTE_VERIFIED' AND source=? AND destination=?",
                          (digest,row["source"],row["destination"])).rowcount!=1:
                raise ValueError("Handoff changed")
        return self.get(digest)

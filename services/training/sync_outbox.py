"""Durable content-addressed scientific publication queue; no network calls."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from .registry_versions import validate_manifest, manifest_data
from .registry_export import canonical_bytes


class SyncOutbox:
    def __init__(self,path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS sync_outbox (
                sha256 TEXT PRIMARY KEY, experiment_id TEXT NOT NULL,
                payload TEXT NOT NULL, state TEXT NOT NULL,
                remote_commit TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def enqueue(self, envelope):
        if set(envelope) != {"manifest","sha256"}:
            raise ValueError("Unexpected publication fields")
        manifest = validate_manifest(envelope["manifest"])
        data = canonical_bytes(manifest_data(manifest))
        digest = hashlib.sha256(data).hexdigest()
        if digest != envelope["sha256"]:
            raise ValueError("Manifest integrity mismatch")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""INSERT INTO sync_outbox(sha256,experiment_id,payload,state)
                VALUES (?,?,?,'PENDING') ON CONFLICT(sha256) DO NOTHING""",
                (digest,manifest.experiment_id,data.decode("utf-8")))
        return digest

    def claim_next(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT sha256,experiment_id,payload FROM sync_outbox
                WHERE state='PENDING' ORDER BY rowid LIMIT 1""").fetchone()
            if row is None:
                return None
            db.execute("UPDATE sync_outbox SET state='PUBLISHING' WHERE sha256=?", (row[0],))
            return {"sha256":row[0],"experiment_id":row[1],"manifest":json.loads(row[2])}

    def confirm(self, digest, remote_commit, verified_remote_digest):
        """Caller must independently read remote bytes and verify digest."""
        if not re.fullmatch(r"[a-f0-9]{40}",remote_commit) or digest != verified_remote_digest:
            raise ValueError("Invalid publication receipt")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,remote_commit FROM sync_outbox WHERE sha256=?", (digest,)).fetchone()
            if row == ("PUBLISHED",remote_commit):
                return
            if row != ("PUBLISHING",None):
                raise ValueError("No matching publication claim")
            db.execute("UPDATE sync_outbox SET state='PUBLISHED',remote_commit=? WHERE sha256=?",
                       (remote_commit,digest))

    def status(self,digest):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state,remote_commit FROM sync_outbox WHERE sha256=?", (digest,)).fetchone()
        return dict(zip(("state","remote_commit"),row)) if row else None

    def pending_publication(self,digest):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT sha256,experiment_id,payload FROM sync_outbox WHERE sha256=? AND state='PUBLISHING'", (digest,)).fetchone()
        return {"sha256":row[0],"experiment_id":row[1],"manifest":json.loads(row[2])} if row else None

    def discard_published_payload(self,digest):
        """Keep receipt, release redundant payload after explicit retention decision."""
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("UPDATE sync_outbox SET payload='' WHERE sha256=? AND state='PUBLISHED'", (digest,)).rowcount == 1

    def list(self,limit=50,offset=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("SELECT sha256,experiment_id,state,remote_commit,created_at FROM sync_outbox ORDER BY rowid DESC LIMIT ? OFFSET ?",(limit,offset)).fetchall()
        return [dict(zip(("sha256","experiment_id","state","remote_commit","created_at"),row)) for row in rows]

    def claim_digest(self,digest):
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM sync_outbox WHERE state='PUBLISHING' LIMIT 1").fetchone():
                raise ValueError("Unresolved publication requires reconciliation")
            row=db.execute("SELECT experiment_id,payload FROM sync_outbox WHERE sha256=? AND state='PENDING'",(digest,)).fetchone()
            if not row:
                raise ValueError("Pending reviewed snapshot required")
            db.execute("UPDATE sync_outbox SET state='PUBLISHING' WHERE sha256=?",(digest,))
        return {"sha256":digest,"experiment_id":row[0],"manifest":json.loads(row[1])}

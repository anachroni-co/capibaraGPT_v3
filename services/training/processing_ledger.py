"""Content-addressed processing identity and local single-controller claims.

The ledger must live on the authoritative controller; it is not a distributed lock.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing


def operation_key(*, input_sha256, operation, implementation_sha, parameters):
    if not re.fullmatch(r"[a-f0-9]{64}", input_sha256):
        raise ValueError("Invalid input digest")
    if not re.fullmatch(r"[a-f0-9]{40}", implementation_sha):
        raise ValueError("Invalid implementation revision")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", operation):
        raise ValueError("Invalid operation")
    if not isinstance(parameters, dict):
        raise ValueError("Parameters must be a mapping")
    payload = json.dumps([input_sha256, operation, implementation_sha, parameters],
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class ProcessingLedger:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS processing_claims (
                operation_key TEXT PRIMARY KEY, target TEXT NOT NULL,
                state TEXT NOT NULL, output_sha256 TEXT)""")

    def claim(self, key, target):
        if not re.fullmatch(r"[a-f0-9]{64}", key) or target not in (
                "local_cpu", "marenostrum5", "google_tpu"):
            raise ValueError("Invalid processing claim")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return db.execute("""INSERT INTO processing_claims VALUES (?,?,'CLAIMED',NULL)
                ON CONFLICT(operation_key) DO NOTHING""", (key,target)).rowcount == 1

    def complete(self, key, target, output_sha256):
        if not re.fullmatch(r"[a-f0-9]{64}", output_sha256):
            raise ValueError("Invalid output digest")
        with closing(sqlite3.connect(self.path)) as db, db:
            if db.execute("""UPDATE processing_claims SET state='COMPLETED',output_sha256=?
                WHERE operation_key=? AND target=? AND state='CLAIMED'""",
                (output_sha256,key,target)).rowcount != 1:
                raise ValueError("No matching active claim")

    def lookup(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT target,state,output_sha256 FROM processing_claims WHERE operation_key=?",
                             (key,)).fetchone()
        return dict(zip(("target","state","output_sha256"),row)) if row else None

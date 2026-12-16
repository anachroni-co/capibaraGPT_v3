"""Local evolution journal sharing the configured Studio SQLite database."""
import json
import sqlite3
from contextlib import closing
from services.training import evolution as e


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EvolutionRegistry:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_checkpoints (
                id TEXT PRIMARY KEY, artifact TEXT UNIQUE NOT NULL,
                descriptor TEXT NOT NULL, snapshot TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_requests (
                id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL,
                payload TEXT NOT NULL, protocol TEXT NOT NULL)""")

    def register(self, record, snapshot):
        """Ingest an already validated registry snapshot and catalogued artifact.

        This records observations, not proof of physical integrity or approval.
        """
        ident = e.from_snapshot(record, snapshot)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT descriptor,snapshot FROM evolution_checkpoints WHERE id=?", (ident,)).fetchone()
            if existing:
                e.require(existing == (encode(record), encode(snapshot)), "Stored identity mismatch")
                return ident, False
            artifact = db.execute("SELECT sha256 FROM artifacts WHERE sha256=?", (record["artifact"],)).fetchone()
            e.require(artifact is not None, "Artifact not catalogued")
            records = [json.loads(row[0]) for row in db.execute("SELECT descriptor FROM evolution_checkpoints")]
            e.lineage(records + [record])
            db.execute("INSERT INTO evolution_checkpoints VALUES (?,?,?,?)",
                       (ident, record["artifact"], encode(record), encode(snapshot)))
            return ident, True

    def plan(self, ident, spec, target, max_minutes, devices):
        """Persist a deterministic evaluation request; no dispatch or reservation."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT descriptor FROM evolution_checkpoints WHERE id=?", (ident,)).fetchone()
            e.require(row is not None, "Checkpoint not registered")
            job = e.request(ident, json.loads(row[0]), spec, target, max_minutes, devices)
            key = e.digest(job)
            prior = db.execute("SELECT payload,protocol FROM evolution_requests WHERE id=?", (key,)).fetchone()
            if prior:
                e.require(prior == (encode(job), encode(spec)), "Stored request mismatch")
                return key, False
            db.execute("INSERT INTO evolution_requests VALUES (?,?,?,?)", (key, ident, encode(job), encode(spec)))
            return key, True

    def inventory(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT descriptor,snapshot FROM evolution_checkpoints ORDER BY id").fetchall()
        records = [json.loads(row[0]) for row in rows]
        snapshots = {record["snapshot"]: json.loads(row[1]) for record,row in zip(records,rows)}
        return records, snapshots

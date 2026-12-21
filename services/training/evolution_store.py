"""Local append-only evolution metadata, sharing Studio's existing artifact catalog.

Trusted local operator boundary: no remote dispatch, artifact access or promotion.
"""
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from . import evolution as e
from . import evolution_scheduler as scheduler
from datetime import datetime, timezone
from .artifact_catalog import ArtifactCatalog
from .evolution_integrity import inspect_weights
from .evolution_orbax import inspect_full_state


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EvolutionStore:
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        with self.transaction() as db:
            e.require(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='artifacts'").fetchone(),
                      "Existing Studio artifact catalog required")
            db.execute("CREATE TABLE IF NOT EXISTS evolution_schema (version INTEGER PRIMARY KEY)")
            db.execute("INSERT OR IGNORE INTO evolution_schema VALUES (1)")
            e.require(db.execute("SELECT version FROM evolution_schema").fetchall() == [(1,)],
                      "Unsupported evolution schema")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_checkpoints (
                id TEXT PRIMARY KEY, artifact TEXT NOT NULL UNIQUE REFERENCES artifacts(sha256),
                descriptor TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_evaluations (
                id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL REFERENCES evolution_checkpoints(id),
                protocol TEXT NOT NULL, payload TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_rankings (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_dispatches (
                id TEXT PRIMARY KEY, target TEXT NOT NULL, job_id TEXT NOT NULL,
                payload TEXT NOT NULL, UNIQUE(target,job_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_queue (
                request_id TEXT PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL, cancelled INTEGER NOT NULL CHECK(cancelled IN (0,1)))""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_scheduler_evidence (
                receipt TEXT PRIMARY KEY REFERENCES evolution_evaluations(id),
                binding TEXT NOT NULL UNIQUE REFERENCES evolution_dispatches(id),
                id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL)""")

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _records(db):
        records = []
        for ident, artifact, raw in db.execute("SELECT id,artifact,descriptor FROM evolution_checkpoints ORDER BY id"):
            node = json.loads(raw)
            e.require(e.checkpoint(node) == ident and node["artifact"] == artifact,
                      "Corrupt checkpoint descriptor")
            records.append(node)
        return records

    def register(self, records, snapshots):
        """Caller supplies manifests previously validated by registry_reader."""
        e.require(type(records) is list and bool(records), "Empty registration batch")
        with self.transaction() as db:
            items = {e.checkpoint(n): n for n in self._records(db)}
            new = {}
            for node in records:
                ident = e.checkpoint(node)
                e.require(node["snapshot"] in snapshots, "Missing existing registry snapshot")
                e.from_snapshot(node, snapshots[node["snapshot"]])
                e.require(db.execute("SELECT 1 FROM artifacts WHERE sha256=?", (node["artifact"],)).fetchone(),
                          "Artifact absent from existing catalog")
                if ident not in items:
                    new[ident] = node
                    items[ident] = node
            e.lineage(list(items.values()))
            db.executemany("INSERT INTO evolution_checkpoints VALUES (?,?,?)",
                           [(i, n["artifact"], canonical(n)) for i, n in new.items()])
            return sorted(new)

    def approve(self, spec, job, report, approved_digest):
        """Import an independently authorized digest; not scheduler attestation."""
        ident = report["checkpoint"]
        with self.transaction() as db:
            nodes = {e.checkpoint(n): n for n in self._records(db)}
            e.require(ident in nodes, "Unknown checkpoint")
            e.require(e.digest(report) == approved_digest, "Approval digest mismatch")
            e.evaluate(ident, nodes[ident], spec, job, report, {approved_digest})
            payload = {"protocol": spec, "request": job, "report": report, "approved_digest": approved_digest}
            receipt = e.digest(payload)
            db.execute("INSERT OR IGNORE INTO evolution_evaluations VALUES (?,?,?,?)",
                       (receipt, ident, e.protocol(spec), canonical(payload)))
            return receipt

    def bind_evaluation_job(self, spec, job, scheduler_id, reviewed_dispatch_digest):
        """Record a trusted operator-reviewed evaluation dispatch, not a reservation."""
        with self.transaction() as db:
            nodes = {e.checkpoint(n): n for n in self._records(db)}
            ident = job["checkpoint"]
            e.require(ident in nodes, "Unknown checkpoint")
            e.validate_request(job, ident, nodes[ident], spec)
            queued = db.execute("SELECT cancelled FROM evolution_queue WHERE request_id=?", (e.digest(job),)).fetchone()
            e.require(queued is None or not queued[0], "Cancelled evaluation request")
            binding = scheduler.binding_for(job, scheduler_id, reviewed_dispatch_digest)
            digest = e.digest(binding)
            previous = db.execute("SELECT id,payload FROM evolution_dispatches WHERE target=? AND job_id=?",
                                  (binding["target"], scheduler_id)).fetchone()
            if previous is not None:
                e.require(previous == (digest, canonical(binding)), "Conflicting evaluation job binding")
            else:
                db.execute("INSERT INTO evolution_dispatches VALUES (?,?,?,?)",
                           (digest, binding["target"], scheduler_id, canonical(binding)))
            return digest

    @staticmethod
    def _evaluation(db, receipt):
        row = db.execute("SELECT payload FROM evolution_evaluations WHERE id=?", (receipt,)).fetchone()
        e.require(row is not None, "Unknown approved receipt")
        payload = json.loads(row[0])
        e.require(e.digest(payload) == receipt, "Corrupt approved receipt")
        return payload

    @staticmethod
    def _binding(db, payload):
        report = payload["report"]
        row = db.execute("SELECT id,payload FROM evolution_dispatches WHERE target=? AND job_id=?",
                         (report["target"], report["job_id"])).fetchone()
        e.require(row is not None, "Evaluation dispatch not registered")
        ident, raw = row
        binding = json.loads(raw)
        e.require(e.digest(binding) == ident, "Corrupt evaluation dispatch")
        scheduler.match_binding(binding, payload)
        return ident, binding

    def attest_slurm(self, receipt, transport):
        """Controller-only; independently query accounting outside the DB lock."""
        with self.transaction() as db:
            payload = self._evaluation(db, receipt)
            binding_id, binding = self._binding(db, payload)
        accounting = scheduler.completed_slurm(transport, binding["job_id"], binding["request"])
        with self.transaction() as db:
            e.require(self._evaluation(db, receipt) == payload and self._binding(db, payload) == (binding_id, binding),
                      "Dispatch changed during observation")
            proof = {"version": 1, "binding": binding_id, "receipt": receipt,
                     "report": e.digest(payload["report"]), "accounting": accounting,
                     "observed_at": datetime.now(timezone.utc).isoformat()}
            scheduler.validate_observation(proof, binding, receipt, payload)
            existing = db.execute("SELECT receipt,id,payload FROM evolution_scheduler_evidence WHERE binding=?",
                                  (binding_id,)).fetchone()
            if existing is not None:
                e.require(existing[0] == receipt, "Evaluation job already attested for another report")
                return self._scheduler_proof(db, receipt, payload)
            ident = e.digest(proof)
            db.execute("INSERT INTO evolution_scheduler_evidence VALUES (?,?,?,?)",
                       (receipt, binding_id, ident, canonical(proof)))
            return {"id": ident, **proof}

    def _scheduler_proof(self, db, receipt, payload):
        row = db.execute("SELECT binding,id,payload FROM evolution_scheduler_evidence WHERE receipt=?",
                         (receipt,)).fetchone()
        e.require(row is not None, "Scheduler observation missing")
        binding_id, ident, raw = row
        proof = json.loads(raw)
        e.require(e.digest(proof) == ident, "Corrupt scheduler observation")
        actual_id, binding = self._binding(db, payload)
        e.require(binding_id == actual_id, "Scheduler binding mismatch")
        scheduler.validate_observation(proof, binding, receipt, payload)
        return {"id": ident, **proof}

    def rank(self, spec, receipts, snapshots, *, verify_files=False, native_contexts=None, require_scheduler=False):
        """Explicit one-receipt-per-checkpoint selection, immutable ranking history."""
        e.require(type(receipts) is list and len(receipts) == len(set(receipts)), "Duplicate receipt")
        verified, blocked = {}, {}
        scheduler_verified, scheduler_blocked = {}, {}
        e.require(not require_scheduler or verify_files, "Scheduler ranking requires physical verification")
        native_contexts = {} if native_contexts is None else native_contexts
        e.require(not native_contexts or verify_files, "Native contexts require verified ranking")
        if verify_files:
            # Never keep a SQLite write transaction open while hashing model bytes.
            with self.transaction() as db:
                candidates = self._records(db)
            catalog = ArtifactCatalog(self.path)
            for node in candidates:
                ident = e.checkpoint(node)
                try:
                    artifact = catalog.lookup(node["artifact"])
                    if node["kind"] == "full_state" and ident in native_contexts:
                        template, expected_metadata = native_contexts[ident]
                        verified[ident] = inspect_full_state(node, artifact, template, expected_metadata)
                    else:
                        verified[ident] = inspect_weights(node, artifact)
                except (ValueError, OSError, UnicodeError, RecursionError, ImportError, RuntimeError) as exc:
                    blocked[ident] = str(exc) if type(exc) is ValueError else "Artifact inspection failed"
        with self.transaction() as db:
            records = self._records(db)
            if verify_files:
                e.require({e.checkpoint(n) for n in records} == set(verified) | set(blocked),
                          "Registration changed during inspection; retry")
            evidence, approved = {}, set()
            for receipt in receipts:
                row = db.execute("SELECT checkpoint,protocol FROM evolution_evaluations WHERE id=?",
                                 (receipt,)).fetchone()
                e.require(row is not None, "Unknown approved receipt")
                ident, protocol = row
                payload = self._evaluation(db, receipt)
                e.require(protocol == e.protocol(spec) and payload["protocol"] == spec,
                          "Receipt protocol mismatch")
                e.require(ident == payload["report"]["checkpoint"] and ident not in evidence,
                          "Ambiguous checkpoint receipt selection")
                evidence[ident] = {k: payload[k] for k in ("request", "report")}
                approved.add(payload["approved_digest"])
                if require_scheduler:
                    try:
                        scheduler_verified[ident] = self._scheduler_proof(db, receipt, payload)
                    except (ValueError, KeyError, TypeError) as exc:
                        scheduler_blocked[ident] = str(exc) if type(exc) is ValueError else "Invalid scheduler evidence"
            if verify_files:
                evidence = {i: v for i, v in evidence.items() if i in verified}
            if require_scheduler:
                evidence = {i: v for i, v in evidence.items() if i in scheduler_verified}
            projection = e.selection(records, spec, evidence, approved, snapshots)
            # Convert tuple-valued cohort keys to canonical JSON representation.
            result = json.loads(canonical({"version": 1, "checkpoints": sorted(e.checkpoint(n) for n in records),
                                           "receipts": sorted(receipts), "projection": projection}))
            if verify_files:
                result.update(version=2, integrity_verified=verified, integrity_blocked=blocked)
            if require_scheduler:
                result.update(version=3, scheduler_verified=scheduler_verified, scheduler_blocked=scheduler_blocked)
            ident = e.digest(result)
            db.execute("INSERT OR IGNORE INTO evolution_rankings VALUES (?,?)", (ident, canonical(result)))
            return {"id": ident, **result}

    def history(self, ident):
        with self.transaction() as db:
            row = db.execute("SELECT payload FROM evolution_rankings WHERE id=?", (ident,)).fetchone()
            e.require(row is not None, "Unknown ranking")
            payload = json.loads(row[0])
            e.require(e.digest(payload) == ident, "Corrupt ranking")
            return {"id": ident, **payload}

"""Reviewed offline migration from main EvolutionStore v1 to runtime registry.

Never modify or replace the source. Preserve its SQLite journals in a new
private copy; legacy reports/rankings/accounting are historical, not approved
runtime bundles or budget reservations. No artifact transfer or remote access.
"""
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from . import evolution as e
from . import evolution_scheduler as scheduler
from .evolution_queue import EvaluationQueue
from .evolution_registry import EvolutionRegistry, encode
from .registry_versions import manifest_data, validate_manifest


@contextmanager
def _copy(source, parent=None):
    source = Path(source).expanduser().resolve(strict=True)
    e.require(source.is_file(), "Existing SQLite source required")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "migration.db"
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(path)) as db:
                src.backup(db)
                db.execute("PRAGMA journal_mode=DELETE")
                yield db, path


def _logical_digest(db):
    h = hashlib.sha256()
    for line in db.iterdump():
        h.update(line.encode("utf-8") + b"\n")
    return h.hexdigest()


def _shape(db, table, columns):
    e.require({r[1] for r in db.execute(f"PRAGMA table_info({table})")} == set(columns.split()),
              f"Unexpected legacy schema: {table}")


def _analyze(db, snapshots):
    e.require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
              and not db.execute("PRAGMA foreign_key_check").fetchone(), "Invalid source database")
    for table, columns in (
        ("evolution_schema", "version"), ("evolution_checkpoints", "id artifact descriptor"),
        ("evolution_evaluations", "id checkpoint protocol payload"), ("evolution_rankings", "id payload"),
        ("evolution_dispatches", "id target job_id payload"), ("evolution_queue", "request_id id payload cancelled"),
        ("evolution_scheduler_evidence", "receipt binding id payload"),
    ):
        _shape(db, table, columns)
    e.require(db.execute("SELECT version FROM evolution_schema").fetchall() == [(1,)],
              "Only main EvolutionStore v1 is supported")
    for table in ("evolution_requests", "evolution_bundles", "evolution_decisions", "evolution_execution_claims"):
        e.require(not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone(),
                  "Mixed runtime and legacy schemas require manual reconciliation")
    e.require(type(snapshots) is dict, "Exact snapshot mapping required")
    nodes = {}
    for ident, artifact, raw in db.execute("SELECT id,artifact,descriptor FROM evolution_checkpoints ORDER BY id"):
        node = json.loads(raw)
        e.require(node["snapshot"] in snapshots, "Reviewed snapshot missing")
        snapshot = snapshots[node["snapshot"]]
        e.require(manifest_data(validate_manifest(snapshot)) == snapshot, "Snapshot not canonical")
        e.require(e.from_snapshot(node, snapshot) == ident and node["artifact"] == artifact,
                  "Legacy checkpoint identity mismatch")
        e.require(db.execute("SELECT 1 FROM artifacts WHERE sha256=?", (artifact,)).fetchone() is not None,
                  "Legacy artifact missing")
        nodes[ident] = node
    e.require(set(snapshots) == {n["snapshot"] for n in nodes.values()}, "Unexpected snapshot in migration input")
    e.lineage(list(nodes.values()))
    requests, reports, bindings = {}, {}, {}

    def add_request(job, spec):
        ident = job["checkpoint"]
        e.require(ident in nodes, "Legacy request checkpoint missing")
        e.validate_request(job, ident, nodes[ident], spec)
        request_id = e.digest(job)
        e.require(request_id not in requests or requests[request_id] == (job, spec), "Conflicting legacy request")
        requests[request_id] = (job, spec)
        return request_id

    for ident, checkpoint, protocol, raw in db.execute("SELECT id,checkpoint,protocol,payload FROM evolution_evaluations"):
        payload = json.loads(raw)
        e.fields(payload, "protocol request report approved_digest")
        job, spec, report = payload["request"], payload["protocol"], payload["report"]
        add_request(job, spec)
        e.require(e.digest(payload) == ident and checkpoint == job["checkpoint"] and e.protocol(spec) == protocol
                  and e.digest(report) == payload["approved_digest"], "Legacy report identity mismatch")
        e.evaluate(checkpoint, nodes[checkpoint], spec, job, report, {payload["approved_digest"]})
        reports[ident] = payload

    queued = 0
    for request_id, ident, raw, cancelled in db.execute("SELECT request_id,id,payload,cancelled FROM evolution_queue"):
        payload = json.loads(raw)
        job, spec = payload["request"], payload["protocol"]
        e.require(add_request(job, spec) == request_id, "Legacy queue request mismatch")
        EvaluationQueue.validated_payload(request_id, (ident, raw, cancelled), job, spec, nodes[job["checkpoint"]])
        queued += 1

    for ident, target, job_id, raw in db.execute("SELECT id,target,job_id,payload FROM evolution_dispatches"):
        binding = json.loads(raw)
        e.fields(binding, "version request checkpoint artifact protocol target job_id reviewed_dispatch")
        e.require(e.digest(binding) == ident and binding["version"] == 1
                  and target == binding["target"] == "marenostrum5" and binding["job_id"] == job_id,
                  "Legacy dispatch identity mismatch")
        scheduler.validate_job_id(job_id)
        for key in ("request", "checkpoint", "artifact", "protocol", "reviewed_dispatch"):
            e.hex_id(binding[key])
        e.require(binding["checkpoint"] in nodes and nodes[binding["checkpoint"]]["artifact"] == binding["artifact"],
                  "Legacy dispatch checkpoint mismatch")
        if binding["request"] in requests:
            job, _ = requests[binding["request"]]
            e.require(scheduler.binding_for(job, job_id, binding["reviewed_dispatch"]) == binding,
                      "Legacy dispatch request mismatch")
        bindings[ident] = binding

    accounting = 0
    for receipt, binding_id, ident, raw in db.execute("SELECT receipt,binding,id,payload FROM evolution_scheduler_evidence"):
        proof = json.loads(raw)
        e.require(e.digest(proof) == ident and receipt in reports and binding_id in bindings,
                  "Legacy scheduler observation corrupt")
        scheduler.validate_observation(proof, bindings[binding_id], receipt, reports[receipt])
        accounting += 1
    rankings = 0
    for ident, raw in db.execute("SELECT id,payload FROM evolution_rankings"):
        e.require(e.digest(json.loads(raw)) == ident, "Legacy ranking digest mismatch")
        rankings += 1

    plan = {"version": 1, "source_digest": _logical_digest(db),
            "snapshots": sorted(snapshots), "checkpoints": sorted(nodes),
            "requests": sorted(requests), "queue_entries": queued,
            "historical_reports": len(reports), "historical_rankings": rankings,
            "historical_bindings": len(bindings), "historical_accounting": accounting,
            "approved_runtime_bundles": 0, "external_budget_reconciliation_required": bool(bindings)}
    return plan, nodes, requests


def preview(source, snapshots):
    """Review a consistent read-only snapshot of all source journals."""
    with _copy(source) as (db, _):
        plan, _, _ = _analyze(db, snapshots)
    return {**plan, "review_digest": e.digest(plan)}


def migrate_copy(source, destination, snapshots, reviewed_digest):
    """Create new DB only after explicit matching plan; never overwrite a file."""
    e.hex_id(reviewed_digest)
    dest = Path(destination).expanduser().absolute()
    e.require(dest.parent.is_dir() and not os.path.lexists(dest), "New destination required")
    with _copy(source, dest.parent) as (db, path):
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            plan, nodes, requests = _analyze(db, snapshots)
            e.require(e.digest(plan) == reviewed_digest, "Reviewed migration changed")
            db.execute("ALTER TABLE evolution_checkpoints ADD COLUMN snapshot TEXT NOT NULL DEFAULT ''")
            for ident, node in nodes.items():
                db.execute("UPDATE evolution_checkpoints SET snapshot=? WHERE id=?",
                           (encode(snapshots[node["snapshot"]]), ident))
            db.execute("""CREATE TABLE evolution_requests (
                id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL, payload TEXT NOT NULL, protocol TEXT NOT NULL)""")
            for request_id, (job, spec) in requests.items():
                saved, _ = EvolutionRegistry.plan_in_transaction(db, job["checkpoint"], spec,
                       job["target"], job["max_minutes"], job["devices"])
                e.require(saved == request_id, "Migrated request identity mismatch")
            # Mark as incompatible with old writers. The existing source remains v1.
            db.execute("UPDATE evolution_schema SET version=2 WHERE version=1")
            # Disable remote operations on the copy, even if source was connected.
            db.execute("""CREATE TABLE IF NOT EXISTS connectivity_policy (
                id INTEGER PRIMARY KEY CHECK(id=1),remote_enabled INTEGER NOT NULL CHECK(remote_enabled IN (0,1)))""")
            db.execute("INSERT OR REPLACE INTO connectivity_policy VALUES (1,0)")
            e.require(not db.execute("PRAGMA foreign_key_check").fetchone(), "Migrated database integrity failure")
        db.close()
        os.chmod(path, 0o600)
        # Same filesystem, atomic no-clobber publication: a concurrent file wins.
        os.link(path, dest)
    return {**plan, "review_digest": reviewed_digest, "remote_enabled": False, "source_modified": False}

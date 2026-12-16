"""Persistent, advisory scientific evaluation queue in Studio's existing DB.

Never dispatches, reserves or refunds accelerator resources.
"""
import json

from . import evolution as e
from .evolution_registry import encode as canonical, EvolutionRegistry


def validate_suite(spec, manifest):
    e.protocol(spec)
    e.fields(manifest, "version datasets")
    e.require(type(manifest["version"]) is int and manifest["version"] == 1, "Unsupported benchmark manifest")
    datasets = manifest["datasets"]
    e.require(type(datasets) is dict and set(datasets) == set(spec["objectives"]), "Benchmark categories mismatch")
    for value in datasets.values():
        e.hex_id(value)
    e.require(e.digest(manifest) == spec["benchmark"], "Benchmark manifest identity mismatch")
    return set(datasets)


def recommend(node, suites):
    """Metadata recommendation only; never infers scientific quality."""
    e.checkpoint(node)
    e.require(type(suites) is list, "Invalid benchmark catalog")
    result = []
    for suite in suites:
        e.fields(suite, "protocol manifest")
        categories = validate_suite(suite["protocol"], suite["manifest"])
        matched = sorted(categories.intersection(node["purposes"]))
        if matched:
            result.append({"protocol": e.protocol(suite["protocol"]), "matched": matched,
                           "categories": sorted(categories)})
    return sorted(result, key=lambda x: (-len(x["matched"]), x["protocol"]))


class EvaluationQueue:
    def __init__(self, store):
        e.require(isinstance(store, EvolutionRegistry), "Canonical runtime registry required")
        self.store = store
        with store.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_queue (
                request_id TEXT PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                payload TEXT NOT NULL, cancelled INTEGER NOT NULL CHECK(cancelled IN (0,1)))""")

    @staticmethod
    def _has(db, table):
        return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None

    @staticmethod
    def _dispatch_state(db, request_id):
        if EvaluationQueue._has(db, "evolution_execution_claims"):
            row = db.execute("SELECT state FROM evolution_execution_claims WHERE request_id=?", (request_id,)).fetchone()
            if row:
                return row[0]
        if EvaluationQueue._has(db, "evolution_dispatches"):
            rows = db.execute("SELECT id,payload FROM evolution_dispatches WHERE json_extract(payload,'$.request')=?",
                              (request_id,)).fetchall()
            for ident, raw in rows:
                e.require(e.digest(json.loads(raw)) == ident, "Corrupt queued dispatch")
            if rows:
                return "LEGACY_BOUND"
        if EvaluationQueue._has(db, "evolution_evaluations") and db.execute(
                "SELECT 1 FROM evolution_evaluations WHERE json_extract(payload,'$.report.request')=?",
                (request_id,)).fetchone():
            return "LEGACY_EVIDENCE"
        if EvaluationQueue._has(db, "evolution_bundles") and db.execute(
                "SELECT 1 FROM evolution_bundles WHERE request_id=?", (request_id,)).fetchone():
            return "EVIDENCE_RECORDED"
        return "QUEUED"

    @staticmethod
    def validated_payload(request_id, row, job, spec, node):
        ident, raw, cancelled = row
        payload = json.loads(raw)
        e.fields(payload, "version request protocol manifest priority matched")
        e.require(type(payload["version"]) is int and payload["version"] == 1
                  and type(payload["priority"]) is int and 0 <= payload["priority"] <= 100
                  and cancelled in (0, 1), "Invalid queue metadata")
        categories = validate_suite(spec, payload["manifest"])
        e.require(e.digest(payload) == ident and e.digest(job) == request_id
                  and payload["request"] == job and payload["protocol"] == spec
                  and payload["matched"] == sorted(categories.intersection(node["purposes"])),
                  "Corrupt queue record")
        return payload

    @classmethod
    def require_queued(cls, db, request_id, job, spec, node):
        row = db.execute("SELECT id,payload,cancelled FROM evolution_queue WHERE request_id=?", (request_id,)).fetchone()
        e.require(row is not None, "Reviewed benchmark queue entry required")
        payload = cls.validated_payload(request_id, row, job, spec, node)
        e.require(not row[2], "Cancelled evaluation request")
        # Dispatch also checks actual committed claims under the same lock.
        return payload["manifest"]

    def enqueue(self, spec, job, manifest, priority=50):
        e.require(type(priority) is int and 0 <= priority <= 100, "Invalid queue priority")
        categories = validate_suite(spec, manifest)
        with self.store.transaction() as db:
            nodes = {e.checkpoint(n): n for n in self.store._records(db)}
            ident = job["checkpoint"]
            e.require(ident in nodes, "Unknown checkpoint")
            e.validate_request(job, ident, nodes[ident], spec)
            request_id = e.digest(job)
            payload = {"version": 1, "request": job, "protocol": spec, "manifest": manifest,
                       "priority": priority, "matched": sorted(categories.intersection(nodes[ident]["purposes"]))}
            self.store.plan_in_transaction(db, ident, spec, job["target"], job["max_minutes"], job["devices"])
            prior = db.execute("SELECT id,payload,cancelled FROM evolution_queue WHERE request_id=?",
                               (request_id,)).fetchone()
            if prior is not None:
                e.require(prior[:2] == (e.digest(payload), canonical(payload)), "Queue request already recorded differently")
                return request_id
            e.require(self._dispatch_state(db, request_id) == "QUEUED", "Evaluation already dispatched")
            db.execute("INSERT INTO evolution_queue VALUES (?,?,?,0)", (request_id, e.digest(payload), canonical(payload)))
            return request_id

    def cancel(self, request_id):
        with self.store.transaction() as db:
            row = db.execute("SELECT cancelled FROM evolution_queue WHERE request_id=?", (request_id,)).fetchone()
            e.require(row is not None, "Unknown queue request")
            e.require(self._dispatch_state(db, request_id) == "QUEUED", "Bound evaluation cannot be cancelled locally")
            db.execute("UPDATE evolution_queue SET cancelled=1 WHERE request_id=?", (request_id,))

    def list(self):
        with self.store.transaction() as db:
            records = []
            nodes = {e.checkpoint(n): n for n in self.store._records(db)}
            for request_id, ident, raw, cancelled in db.execute(
                    "SELECT request_id,id,payload,cancelled FROM evolution_queue ORDER BY request_id"):
                request = db.execute("SELECT checkpoint,payload,protocol FROM evolution_requests WHERE id=?",
                                     (request_id,)).fetchone()
                e.require(request is not None and request[0] in nodes, "Queue request absent from registry")
                job, spec = map(json.loads, request[1:])
                e.validate_request(job, request[0], nodes[request[0]], spec)
                payload = self.validated_payload(request_id, (ident, raw, cancelled), job, spec, nodes[request[0]])
                state = self._dispatch_state(db, request_id)
                e.require(not cancelled or state in ("QUEUED", "LEGACY_EVIDENCE"), "Cancelled queue has a dispatch")
                records.append({"id": request_id, "state": "CANCELLED" if cancelled else state, **payload})
            return records

    def plan(self, capabilities, *, mn5_budget_view):
        """One advisory batch over current real reservation projection.

        The trusted caller supplies the existing BudgetView and capabilities.
        Google TPU stays blocked regardless of allocation capability.
        """
        from training.hpc.compute_router import Task, Target, plan_route

        budget = mn5_budget_view.snapshot(limit=1)
        remaining = budget["remaining_gpu_minutes"]
        e.require(remaining is None or type(remaining) is int and remaining >= 0, "Invalid observed budget")
        # A legacy gap or over-budget reading must never allow an eligible item.
        if budget["legacy_unaccounted_jobs"] or budget["over_budget"]:
            remaining = None
        with self.store.transaction() as db:
            unreconciled = (db.execute("SELECT COUNT(*) FROM evolution_dispatches").fetchone()[0]
                            if self._has(db, "evolution_dispatches") else 0)
            uncertain = (db.execute("SELECT COUNT(*) FROM evolution_execution_claims WHERE target='marenostrum5' AND state='SUBMITTING'").fetchone()[0]
                         if self._has(db, "evolution_execution_claims") else 0)
        # Native claims already count in BudgetView; legacy external bindings do not.
        if unreconciled or uncertain:
            remaining = None
        for key in ("devices_per_node", "max_nodes", "max_minutes"):
            e.positive(budget[key])
        available = remaining
        rows = [r for r in self.list() if r["state"] == "QUEUED"]
        rows.sort(key=lambda r: (-r["priority"], -len(r["matched"]), r["request"]["accelerator_minutes"], r["id"]))
        items = []
        for row in rows:
            job = row["request"]
            target = Target(job["target"])
            cost = job["accelerator_minutes"]
            reason = None
            if target == Target.GOOGLE_TPU:
                reason = "TPU evaluation dispatch disabled"
            elif not all(plan_route(Task.LARGE_EVAL, ds, capabilities, preferred=target).selected == target
                         for ds in row["manifest"]["datasets"].values()):
                reason = "Evaluation capability or staged benchmark unavailable"
            elif (job["devices"] % budget["devices_per_node"] != 0 or
                  job["devices"] // budget["devices_per_node"] > budget["max_nodes"] or
                  job["max_minutes"] > budget["max_minutes"]):
                reason = "Request outside MN5 profile"
            elif available is None or cost > available:
                reason = "Observed budget unavailable or insufficient"
            else:
                available -= cost
            items.append({"id": row["id"], "target": job["target"], "accelerator_minutes": cost,
                          "state": "BLOCKED" if reason else "PLANNABLE", "reason": reason,
                          "requires_confirmation": True})
        return {"advisory_only": True, "reserves_resources": False, "observed_mn5_gpu_minutes": remaining,
                "projected_mn5_gpu_minutes": available,
                "unreconciled_evaluation_dispatches": unreconciled, "uncertain_evaluation_claims": uncertain,
                "items": items}

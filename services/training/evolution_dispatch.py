"""Trusted local evaluation dispatch boundary. No production adapter is enabled here.

The adapter must independently verify staging/runtime/evaluator identity; returning
a readiness capability is an attestation from trusted deployment code, not a
claim accepted from an HTTP client or evaluator result.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
import json
import re
import sqlite3
from pathlib import Path
from typing import Protocol

from services.training import evolution as e
from services.training.connectivity import Connectivity
from services.training.evolution_registry import encode, EvolutionRegistry
from services.training.evolution_queue import EvaluationQueue
from services.training.evolution_scheduler import job_name, validate_job_id
from services.training.evolution_journal import EvidenceJournal
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef
from training.hpc.compute_router import Capability, Target, Task, plan_route
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.providers.google_tpu import TPUProfile


@dataclass(frozen=True)
class EvaluationPlan:
    # Immutable canonical JSON passed only to trusted local deployment adapters.
    payload: str

    def data(self):
        return json.loads(self.payload)

    @property
    def digest(self):
        return e.digest(self.data())


@dataclass(frozen=True)
class Readiness:
    plan_digest: str
    capability: Capability


class EvaluationAdapter(Protocol):
    def inspect(self, plan: EvaluationPlan) -> Readiness:
        """Read-only check of exact staged checkpoint, benchmark, evaluator and hardware."""
        ...

    def submit(self, plan: EvaluationPlan) -> JobRef:
        """Submit once; return the authoritative scheduler acknowledgement."""
        ...


class EvaluationDispatch:
    """Explicit local confirmation, atomic reservation, no automatic retry.

    A real adapter is mandatory per target. In particular, TPU allocation
    readiness alone is not an EvaluationAdapter. No implicit training fallback.
    """
    def __init__(self, path, *, adapters=None, mn5=None, tpu=None):
        self.path = str(path)
        # Main has a separate external-binding journal and a different checkpoint
        # schema. Never silently adopt it or introduce tables into that database.
        e.require(Path(self.path).is_file(), "Existing runtime registry required")
        with closing(sqlite3.connect(self.path)) as db:
            checkpoint_columns = {r[1] for r in db.execute("PRAGMA table_info(evolution_checkpoints)")}
            request_columns = {r[1] for r in db.execute("PRAGMA table_info(evolution_requests)")}
            e.require(checkpoint_columns == {"id", "artifact", "descriptor", "snapshot"}
                      and request_columns == {"id", "checkpoint", "payload", "protocol"},
                      "Incompatible evolution registry; reviewed migration required")
            self._no_external_bindings(db)
        self.policy = Connectivity(path)
        self.registry = ExperimentRegistry(path)
        EvidenceJournal(path)
        self.queue = EvaluationQueue(EvolutionRegistry(path))
        self.adapters = dict(adapters or {})
        self.profiles = {Target.MARENOSTRUM5: mn5, Target.GOOGLE_TPU: tpu}
        e.require(set(self.adapters) <= set(self.profiles), "Unsupported evaluator target")
        e.require(mn5 is None or isinstance(mn5, ClusterConfig), "Invalid MN5 profile")
        e.require(tpu is None or isinstance(tpu, TPUProfile), "Invalid TPU profile")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_execution_claims (
                request_id TEXT PRIMARY KEY, target TEXT NOT NULL,
                plan_digest TEXT NOT NULL, payload TEXT NOT NULL,
                accelerator_minutes INTEGER NOT NULL CHECK(accelerator_minutes > 0),
                state TEXT NOT NULL CHECK(state IN ('SUBMITTING','SUBMITTED')),
                job_id TEXT, actor TEXT NOT NULL, reason TEXT NOT NULL,
                claimed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                confirmed_at TEXT,
                CHECK((state='SUBMITTING' AND job_id IS NULL) OR
                      (state='SUBMITTED' AND job_id IS NOT NULL)),
                UNIQUE(target, job_id))""")

    def _plan(self, db, request_id):
        e.hex_id(request_id)
        row = db.execute("""SELECT r.checkpoint,r.payload,r.protocol,c.descriptor,c.snapshot,
                   a.sha256,a.size_bytes,a.owner,a.locator
            FROM evolution_requests r JOIN evolution_checkpoints c ON c.id=r.checkpoint
            JOIN artifacts a ON a.sha256=c.artifact WHERE r.id=?""", (request_id,)).fetchone()
        e.require(row is not None, "Registered request and catalogued artifact required")
        ident = row[0]
        request, spec, node, snapshot = map(json.loads, row[1:5])
        e.require(e.from_snapshot(node, snapshot) == ident, "Stored checkpoint mismatch")
        e.validate_request(request, ident, node, spec)
        e.require(e.digest(request) == request_id, "Stored request digest mismatch")
        e.require(node["kind"] == "full_state", "Full-state evaluation required")
        manifest = self.queue.require_queued(db, request_id, request, spec, node)
        artifact = dict(zip(("sha256", "size_bytes", "owner", "locator"), row[5:]))
        target = Target(request["target"])
        profile = self.profiles[target]
        e.require(profile is not None and target in self.adapters, "Evaluation adapter not configured")
        e.require(artifact["sha256"] == node["artifact"] and artifact["size_bytes"] > 0,
                  "Artifact identity or size invalid")
        minutes, devices = request["max_minutes"], request["devices"]
        if target == Target.MARENOSTRUM5:
            e.require(artifact["owner"] == "gpfs", "Checkpoint not staged on target")
            e.require(devices % 4 == 0 and devices <= profile.max_nodes * 4
                      and minutes <= profile.max_minutes, "MN5 allocation outside limits")
            e.require(profile.total_gpu_minutes is not None, "Explicit cumulative GPU budget required")
            budget = profile.total_gpu_minutes
        else:
            e.require(artifact["owner"] == "gcs", "Checkpoint not staged on target")
            e.require(devices == profile.expected_devices, "TPU device allocation mismatch")
            budget = profile.max_chip_minutes
        e.require(request["accelerator_minutes"] <= budget, "Evaluation budget exceeded")
        return EvaluationPlan(encode({"version": 1, "request_id": request_id,
            "request": request, "protocol": spec, "manifest": manifest,
            "scheduler_name": job_name(request_id) if target == Target.MARENOSTRUM5 else None,
            "descriptor": node, "artifact": artifact, "deployment": e.digest(asdict(profile)), "cumulative_budget": budget}))

    @staticmethod
    def _no_external_bindings(db):
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_dispatches'").fetchone():
            e.require(db.execute("SELECT 1 FROM evolution_dispatches LIMIT 1").fetchone() is None,
                      "External evaluation bindings require budget reconciliation")

    queue_state = staticmethod(EvaluationQueue._dispatch_state)

    @classmethod
    def _unclaimed(cls, db, request_id):
        cls._no_external_bindings(db)
        e.require(db.execute("SELECT 1 FROM evolution_execution_claims WHERE request_id=?",
                             (request_id,)).fetchone() is None, "Evaluation already claimed")
        e.require(cls.queue_state(db, request_id) != "LEGACY_EVIDENCE", "Historical evaluation requires a new request identity")
        e.require(db.execute("SELECT 1 FROM evolution_bundles WHERE request_id=?",
                             (request_id,)).fetchone() is None, "Existing evidence requires a new request identity")

    def preview(self, request_id):
        """Read-only preflight; no reservation, network call when offline, or promotion."""
        self.policy.require()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            plan = self._plan(db, request_id)
            self._unclaimed(db, request_id)
        data = plan.data()
        target = Target(data["request"]["target"])
        self.policy.require()
        readiness = self.adapters[target].inspect(plan)
        e.require(isinstance(readiness, Readiness) and readiness.plan_digest == plan.digest,
                  "Evaluation readiness not bound to plan")
        for dataset in data["manifest"]["datasets"].values():
            route = plan_route(Task.LARGE_EVAL, dataset, (readiness.capability,), preferred=target)
            e.require(route.selected == target and route.requires_confirmation,
                      "Evaluation target or benchmark not ready")
        return plan

    def dispatch(self, request_id, expected_plan_digest, *, actor, reason):
        """Repeat preflight, compare reviewed plan, then reserve before any submit.

        If submit or receipt persistence fails, SUBMITTING and the full reservation
        remain. No automatic retry or budget release is permitted.
        """
        e.hex_id(expected_plan_digest)
        for value in (actor, reason):
            e.require(type(value) is str and 0 < len(value.strip()) <= 512 and len(value) <= 512,
                      "Explicit operator attribution required")
        plan = self.preview(request_id)
        e.require(plan.digest == expected_plan_digest, "Reviewed plan changed")
        data = plan.data()
        target = Target(data["request"]["target"])
        units, budget = data["request"]["accelerator_minutes"], data["cumulative_budget"]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            e.require(db.execute("SELECT remote_enabled FROM connectivity_policy WHERE id=1").fetchone()
                      == (1,), "Remote operations disabled")
            e.require(self._plan(db, request_id) == plan, "Reviewed plan changed during claim")
            self._unclaimed(db, request_id)
            e.require(db.execute("SELECT 1 FROM evolution_execution_claims WHERE target=? AND state='SUBMITTING'",
                                 (target.value,)).fetchone() is None, "Uncertain evaluation requires reconciliation")
            if target == Target.MARENOSTRUM5:
                legacy = db.execute("""SELECT COUNT(*) FROM submissions s WHERE NOT EXISTS
                       (SELECT 1 FROM reservations r WHERE r.experiment_id=s.experiment_id)""").fetchone()[0]
                e.require(not legacy, "Legacy jobs require budget reconciliation")
                used = self.registry._used(db)
            else:
                used = db.execute("""SELECT COALESCE(SUM(accelerator_minutes),0)
                    FROM evolution_execution_claims WHERE target=?""", (target.value,)).fetchone()[0]
            e.require(used + units <= budget, "Cumulative evaluation budget exceeded")
            db.execute("""INSERT INTO evolution_execution_claims
                (request_id,target,plan_digest,payload,accelerator_minutes,state,actor,reason)
                VALUES (?,?,?,?,?,'SUBMITTING',?,?)""",
                (request_id,target.value,plan.digest,plan.payload,units,actor,reason))
        self.policy.require()
        ref = self.adapters[target].submit(plan)
        e.require(isinstance(ref, JobRef) and ref.provider == target.value,
                  "Invalid evaluation scheduler acknowledgement")
        e.require(type(ref.scheduler_id) is str and
                  re.fullmatch(r"[A-Za-z0-9_-]{1,128}", ref.scheduler_id),
                  "Invalid evaluation scheduler ID")
        if target == Target.MARENOSTRUM5:
            validate_job_id(ref.scheduler_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            e.require(target != Target.MARENOSTRUM5 or not (
                db.execute("SELECT 1 FROM submissions WHERE job_id=?", (ref.scheduler_id,)).fetchone() or
                db.execute("SELECT 1 FROM recovery_receipts WHERE job_id=?", (ref.scheduler_id,)).fetchone()
            ), "Scheduler job already registered for training")
            e.require(db.execute("SELECT 1 FROM evolution_execution_claims WHERE target=? AND job_id=?",
                       (target.value, ref.scheduler_id)).fetchone() is None, "Duplicate scheduler acknowledgement")
            e.require(db.execute("""UPDATE evolution_execution_claims SET state='SUBMITTED',job_id=?,
                      confirmed_at=CURRENT_TIMESTAMP WHERE request_id=? AND state='SUBMITTING'
                      AND plan_digest=?""", (ref.scheduler_id, request_id, plan.digest)).rowcount == 1,
                      "Missing evaluation claim")
        return ref

    def status(self, request_id):
        """Local reservation/acknowledgement state, not scheduler or evidence status."""
        e.hex_id(request_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            row = db.execute("""SELECT request_id,target,plan_digest,accelerator_minutes,state,
                  job_id,claimed_at,confirmed_at FROM evolution_execution_claims WHERE request_id=?""",
                  (request_id,)).fetchone()
        return dict(row) if row else None

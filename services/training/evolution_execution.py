"""Append-only controller observations of managed MN5 evaluation allocations.

A transport must be injected by trusted deployment code. No API accepts scheduler
observations from a report, no new job is submitted, and no budget is refunded.
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from services.training import evolution as e
from services.training.connectivity import Connectivity
from services.training.evolution_registry import encode
from services.training.evolution_scheduler import job_name, terminal_slurm, validate_job_id


def _has(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def _claim(db, request_id):
    if not _has(db, "evolution_execution_claims"):
        return None
    return db.execute("""SELECT target,plan_digest,payload,accelerator_minutes,state,job_id
        FROM evolution_execution_claims WHERE request_id=?""", (request_id,)).fetchone()


def _plan(db, request_id, claim):
    target, digest, raw, reserved, _, _ = claim
    plan = json.loads(raw)
    request = plan["request"]
    canonical = db.execute("SELECT payload FROM evolution_requests WHERE id=?", (request_id,)).fetchone()
    e.require(canonical is not None and json.loads(canonical[0]) == request and
              e.digest(request) == request_id and plan["request_id"] == request_id and
              e.digest(plan) == digest and request["target"] == target and
              request["accelerator_minutes"] == reserved, "Stored execution plan mismatch")
    return request


def _proof(db, request_id, claim, accounting):
    request = _plan(db, request_id, claim)
    target, plan_digest, _, reserved, _, job_id = claim
    e.fields(accounting, "target job_id job_name state exit_code elapsed_seconds allocated_gpus")
    e.require(target == accounting["target"] == "marenostrum5" and
              job_id == accounting["job_id"] and accounting["job_name"] == job_name(request_id),
              "Execution observation identity mismatch")
    seconds, devices = accounting["elapsed_seconds"], accounting["allocated_gpus"]
    e.require(type(seconds) is int and 0 <= seconds <= 999999999 and
              type(devices) is int and 0 <= devices <= 999999, "Invalid allocation accounting")
    allocated = seconds * devices
    excess = max(0, (allocated + 59) // 60 - reserved)
    eligible = (accounting["state"] == "COMPLETED" and accounting["exit_code"] == "0:0"
                and devices == request["devices"] and 0 < seconds <= request["max_minutes"] * 60)
    return {"version": 1, "request": request_id, "plan": plan_digest,
            "accounting": accounting, "allocated_gpu_seconds": allocated,
            "excess_gpu_minutes": excess, "eligible": eligible}


def observation(db, request_id):
    """Revalidate the persisted proof against the exact confirmed plan."""
    if not _has(db, "evolution_execution_observations"):
        return None
    row = db.execute("""SELECT digest,payload,allocated_gpu_seconds,excess_gpu_minutes
        FROM evolution_execution_observations WHERE request_id=?""", (request_id,)).fetchone()
    if row is None:
        return None
    claim = _claim(db, request_id)
    e.require(claim is not None and claim[4] == "SUBMITTED", "Confirmed execution required")
    proof = json.loads(row[1])
    e.require(e.digest(proof) == row[0] and proof == _proof(db, request_id, claim, proof["accounting"])
              and (proof["allocated_gpu_seconds"], proof["excess_gpu_minutes"]) == row[2:],
              "Stored execution observation mismatch")
    return proof


def require_completed(db, request_id):
    """Historical/manual bundles without a managed claim retain their old contract."""
    claim = _claim(db, request_id)
    if claim is None:
        return
    e.require(claim[0] == "marenostrum5", "TPU scheduler verification not enabled")
    proof = observation(db, request_id)
    e.require(proof is not None and proof["eligible"], "Verified successful evaluation completion required")


class ExecutionJournal:
    def __init__(self, path, transport):
        self.path = str(path)
        self.transport = transport
        # Reject legacy or unrelated databases before creating anything.
        e.require(Path(self.path).is_file(), "Existing runtime registry required")
        with closing(sqlite3.connect(self.path)) as db, db:
            e.require(_has(db, "evolution_execution_claims"), "Managed execution registry required")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_execution_observations (
                request_id TEXT PRIMARY KEY, digest TEXT NOT NULL, payload TEXT NOT NULL,
                allocated_gpu_seconds INTEGER NOT NULL CHECK(allocated_gpu_seconds >= 0),
                excess_gpu_minutes INTEGER NOT NULL CHECK(excess_gpu_minutes >= 0),
                actor TEXT NOT NULL, reason TEXT NOT NULL,
                observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        self.policy = Connectivity(path)

    def reconcile(self, request_id, scheduler_id, *, actor, reason):
        """Read exact terminal SLURM row; optionally recover a lost acknowledgement.

        The operator supplies a scheduler ID obtained independently, never retries
        submit. No lock is held during the remote call. Claims and policy are
        compared again inside the write transaction.
        """
        e.hex_id(request_id)
        validate_job_id(scheduler_id)
        for value in (actor, reason):
            e.require(type(value) is str and 0 < len(value.strip()) <= 512 and len(value) <= 512,
                      "Explicit operator attribution required")
        self.policy.require()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            claim = _claim(db, request_id)
            e.require(claim is not None and claim[0] == "marenostrum5", "Managed MN5 claim required")
            _plan(db, request_id, claim)
            e.require(claim[4] == "SUBMITTING" or claim[5] == scheduler_id, "Scheduler receipt mismatch")
        self.policy.require()
        accounting = terminal_slurm(self.transport, scheduler_id, request_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            e.require(db.execute("SELECT remote_enabled FROM connectivity_policy WHERE id=1").fetchone()
                      == (1,), "Remote operations disabled")
            e.require(_claim(db, request_id) == claim, "Execution claim changed during observation")
            e.require(not (db.execute("SELECT 1 FROM submissions WHERE job_id=?", (scheduler_id,)).fetchone()
                          or db.execute("SELECT 1 FROM recovery_receipts WHERE job_id=?", (scheduler_id,)).fetchone()
                          or db.execute("""SELECT 1 FROM evolution_execution_claims
                              WHERE target='marenostrum5' AND job_id=? AND request_id<>?""",
                              (scheduler_id, request_id)).fetchone()), "Scheduler job already registered")
            if claim[4] == "SUBMITTING":
                db.execute("""UPDATE evolution_execution_claims SET state='SUBMITTED',job_id=?,
                    confirmed_at=CURRENT_TIMESTAMP WHERE request_id=?""", (scheduler_id, request_id))
            confirmed = _claim(db, request_id)
            proof = _proof(db, request_id, confirmed, accounting)
            prior = observation(db, request_id)
            if prior is not None:
                e.require(prior == proof, "Conflicting terminal observation")
                return prior
            db.execute("""INSERT INTO evolution_execution_observations
                (request_id,digest,payload,allocated_gpu_seconds,excess_gpu_minutes,actor,reason)
                VALUES (?,?,?,?,?,?,?)""",
                (request_id, e.digest(proof), encode(proof), proof["allocated_gpu_seconds"],
                 proof["excess_gpu_minutes"], actor, reason))
            return proof

    def status(self, request_id):
        e.hex_id(request_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            return observation(db, request_id)

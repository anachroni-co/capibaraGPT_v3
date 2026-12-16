"""Reconcile existing Studio checkpoint observations with locally reviewed metadata."""
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from threading import Lock

from . import evolution as e
from .evolution_ingest import reconcile
from .evolution_registry import EvolutionRegistry, encode


class ReviewedDescriptors:
    """Trusted local operator inbox; never an HTTP upload or artifact owner."""

    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_reviewed_descriptors (
                experiment TEXT NOT NULL, attempt INTEGER NOT NULL, step INTEGER NOT NULL,
                kind TEXT NOT NULL, artifact TEXT UNIQUE NOT NULL, descriptor TEXT NOT NULL,
                PRIMARY KEY (experiment,attempt,step,kind))""")

    def stage(self, record):
        # The real snapshot digest is assigned only by the observation monitor.
        e.require(type(record) is dict and "snapshot" not in record, "Supply descriptor without snapshot")
        e.checkpoint(dict(record, snapshot="0" * 64))
        key = (record["experiment"], record["attempt"], record["step"], record["kind"])
        payload = encode(record)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = db.execute("SELECT job_id FROM attempts WHERE experiment_id=? AND number=?", key[:2]).fetchone()
            e.require(job is not None and bool(job[0]), "Confirmed attempt required")
            artifact = db.execute("SELECT sha256 FROM artifacts WHERE sha256=?", (record["artifact"],)).fetchone()
            e.require(artifact is not None, "Artifact not catalogued")
            prior = db.execute("""SELECT descriptor FROM evolution_reviewed_descriptors
                WHERE experiment=? AND attempt=? AND step=? AND kind=?""", key).fetchone()
            if prior is not None:
                e.require(prior[0] == payload, "Conflicting reviewed descriptor")
                return False
            reused = db.execute("SELECT 1 FROM evolution_reviewed_descriptors WHERE artifact=?", (record["artifact"],)).fetchone()
            e.require(reused is None, "Artifact already staged for another observation")
            db.execute("INSERT INTO evolution_reviewed_descriptors VALUES (?,?,?,?,?,?)",
                       (*key, record["artifact"], payload))
            return True

    def observed(self, experiment, attempt, steps):
        """Read only matching markers; never scan a remote filesystem."""
        if not steps:
            return []
        e.require(len(steps) <= 100, "Observation page exceeds bound")
        placeholders = ",".join("?" for _ in steps)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(f"""SELECT descriptor FROM evolution_reviewed_descriptors
                WHERE experiment=? AND attempt=? AND step IN ({placeholders})
                ORDER BY step,kind""", (experiment, attempt, *sorted(steps))).fetchall()
        return [json.loads(row[0]) for row in rows]


class EvolutionMonitor:
    def __init__(self, store, runtime_evidence, config):
        e.require(type(config) is dict and set(config) <= {"evaluation"}, "Invalid monitor configuration")
        e.require(runtime_evidence is not None and store.path == runtime_evidence.path,
                  "Canonical runtime evidence database required")
        self.store = store
        self.runtime_evidence = runtime_evidence
        self.registry = EvolutionRegistry(store.path)
        self.reviewed = ReviewedDescriptors(store.path)
        self.evaluation = deepcopy(config.get("evaluation"))
        if self.evaluation is not None:
            e.fields(self.evaluation, "spec target max_minutes devices")
            e.protocol(self.evaluation["spec"])
            e.require(type(self.evaluation["target"]) is str and self.evaluation["target"] in e.REMOTE,
                      "Unsupported evaluation target")
            for key, bound in (("max_minutes", 1440), ("devices", 1024)):
                e.positive(self.evaluation[key])
                e.require(self.evaluation[key] <= bound, "Evaluation plan exceeds bounds")
        self.lock = Lock()

    def observe(self, ident, job, markers):
        """Use the exact existing monitor read; no extra provider calls."""
        from .registry_export_v2 import export_v2, checkpoint_observation
        experiment = self.store.get(ident)
        attempts = self.store.attempts(ident)
        # A concurrent recovery must not attribute old-job markers to a new attempt.
        latest = attempts[-1] if attempts else None
        e.require(latest is not None and latest["job_id"] == job.scheduler_id,
                  "Checkpoint read no longer matches latest attempt")
        runtime = next((r for r in self.runtime_evidence.list(ident)
                        if r["attempt"] == latest["number"]), None)
        observation = checkpoint_observation(job, latest["number"], markers, runtime)
        return self.reconcile_snapshot(export_v2(experiment, attempts, job.provider, [observation]))

    def reconcile_snapshot(self, envelope):
        """Accept only internally produced, canonical v2 snapshots."""
        from .registry_versions import ManifestV2, manifest_data
        e.fields(envelope, "manifest sha256")
        manifest = manifest_data(ManifestV2.model_validate(envelope["manifest"]))
        e.require(manifest == envelope["manifest"] and e.digest(manifest) == envelope["sha256"],
                  "Invalid monitor snapshot digest")
        experiment = manifest["experiment_id"]
        with self.lock:
            records, _ = self.registry.inventory()
            nodes, _ = e.lineage(records)
            known = defaultdict(dict)
            for record in records:
                if record["experiment"] == experiment:
                    known[(record["attempt"], record["step"])][record["kind"]] = record
            attempts = {a["number"]: a for a in manifest["attempts"]}
            descriptors, reasons, unavailable = {}, {}, []
            for observation in manifest["observations"]:
                number = observation["attempt"]
                if observation["checkpoints"] is None:
                    unavailable.append(number)
                    continue
                steps = {c["step"] for c in observation["checkpoints"] if c["metadata_present"]}
                runtime = observation["runtime"]
                if not runtime or runtime["schema_version"] != "1.1":
                    reasons.update({(number, step): "managed_runtime_missing" for step in steps})
                    continue
                if runtime["source"]["worktree_clean"] is not True or runtime["source"]["sha"] is None:
                    reasons.update({(number, step): "runtime_source_unpinned" for step in steps})
                    continue
                # Known identities remain replayable even if originally registered by CLI.
                candidates = {step: dict(known.get((number, step), {})) for step in steps}
                for record in self.reviewed.observed(experiment, number, steps):
                    candidates[record["step"]][record["kind"]] = record
                for step, by_kind in candidates.items():
                    reasons[(number, step)] = "reviewed_descriptor_missing"
                    accepted = []
                    for record in by_kind.values():
                        attempt = attempts[number]
                        if attempt["parent_number"] is not None:
                            # Conservative: each recovered full-state checkpoint
                            # points at the exact recorded recovery source.
                            e.require(record["operation"] == "resume" and record["kind"] == "full_state",
                                      "Recovery descriptor must declare full-state resume")
                            parent = nodes.get(record["parents"][0])
                            if parent is None:
                                reasons[(number, step)] = "recovery_parent_not_registered"
                                continue
                            e.require((parent["experiment"], parent["attempt"], parent["step"], parent["kind"]) ==
                                      (experiment, attempt["parent_number"], attempt["checkpoint_step"], "full_state"),
                                      "Descriptor does not match recovery lineage")
                        accepted.append(record)
                    if accepted:
                        descriptors[(number, step)] = accepted
            result = reconcile(self.registry, manifest, descriptors, evaluation=self.evaluation)
        for pending in result["pending"]:
            pending["reason"] = reasons[(pending["attempt"], pending["step"])]
        return {"version": 1, "snapshot": envelope["sha256"], **result,
                "unavailable_attempts": unavailable,
                "status": "incomplete" if result["pending"] or unavailable else "reconciled",
                "promotion_authorized": False, "submission_authorized": False}


def configured_monitor(store, runtime_evidence, cfg):
    """Disabled unless explicitly configured in the server deployment profile."""
    if "evolution_monitor" not in cfg:
        return None
    return EvolutionMonitor(store, runtime_evidence, cfg["evolution_monitor"])

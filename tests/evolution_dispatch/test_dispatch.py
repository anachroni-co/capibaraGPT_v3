"""Real SQLite and provider contracts; no network or accelerator."""
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution"))
from test_evolution import fixture
from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.budget_view import BudgetView
from services.training.connectivity import Connectivity
from services.training.evolution_dispatch import EvaluationDispatch, Readiness
from services.training.evolution_registry import EvolutionRegistry
from services.training.evolution_queue import EvaluationQueue
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef
from training.hpc.compute_router import Capability, Target, Task
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.providers.google_tpu import GoogleTPUPreflight, TPUProfile


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "studio.db"
        self.catalog = ArtifactCatalog(self.path)
        self.reg = EvolutionRegistry(self.path)
        self.queue = EvaluationQueue(self.reg)
        self.policy = Connectivity(self.path)
        self.policy.set(True)
        self.training = ExperimentRegistry(self.path)
        self.mn5 = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python",
                                 "/runs", 2, 60, 16, 128, 100)
        self.tpu = TPUProfile("project", "zone", "node", "v5e-64", 64, 640)
        self.records, self.spec, _, self.snapshots = fixture()
        self.manifest = {"version": 1, "datasets": {k: str(i+7)*64 for i,k in enumerate(self.spec["objectives"])}}
        self.spec["benchmark"] = e.digest(self.manifest)
        self.nodes = []
        for i, record in enumerate(self.records[:3]):
            n = dict(record, kind="full_state", parents=[e.checkpoint(self.nodes[0])] if i else [])
            owner = "gcs" if i == 2 else "gpfs"
            self.catalog.register(n["artifact"], 8, owner,
                                  "gs://bucket/manifest" if owner == "gcs" else "/private/" + n["artifact"])
            self.reg.register(n, self.snapshots[n["snapshot"]])
            self.nodes.append(n)
        self.ids = [e.checkpoint(n) for n in self.nodes]
        self.req = self.plan(0)
        self.req2 = self.plan(1)
        self.req_tpu = self.plan(2, "google_tpu", 10, 64)
        self.gpu_adapter = self.adapter(Target.MARENOSTRUM5, "700")
        self.tpu_adapter = self.adapter(Target.GOOGLE_TPU, "tpu_receipt")
        self.dispatcher = self.create()

    def plan(self, i, target="marenostrum5", minutes=10, devices=4):
        job = e.request(self.ids[i], self.nodes[i], self.spec, target, minutes, devices)
        return self.queue.enqueue(self.spec, job, self.manifest)

    def adapter(self, target, receipt):
        adapter = Mock()
        adapter.inspect.side_effect = lambda plan: Readiness(
            plan.digest, Capability(target, True, frozenset({Task.LARGE_EVAL}),
                                    frozenset(self.manifest["datasets"].values())))
        adapter.submit.return_value = JobRef(target.value, receipt)
        return adapter

    def create(self, **kwargs):
        config = dict(adapters={Target.MARENOSTRUM5: self.gpu_adapter,
                                Target.GOOGLE_TPU: self.tpu_adapter}, mn5=self.mn5, tpu=self.tpu)
        config.update(kwargs)
        return EvaluationDispatch(self.path, **config)

    def send(self, ident=None, dispatcher=None):
        d = dispatcher or self.dispatcher
        ident = ident or self.req
        plan = d.preview(ident)
        return d.dispatch(ident, plan.digest, actor="operator", reason="reviewed run")

    def test_preview_and_confirm(self):
        plan = self.dispatcher.preview(self.req)
        self.assertEqual(plan.data()["request_id"], self.req)
        self.assertEqual(plan.data()["artifact"]["owner"], "gpfs")
        self.assertEqual(plan.data()["protocol"], self.spec)
        self.assertIsNone(self.dispatcher.status(self.req))
        self.gpu_adapter.submit.assert_not_called()
        def submit(p):
            claimed = self.dispatcher.status(self.req)
            self.assertEqual(claimed["state"], "SUBMITTING")
            self.assertEqual(claimed["accelerator_minutes"], 40)
            return JobRef("marenostrum5", "700")
        self.gpu_adapter.submit.side_effect = submit
        self.assertEqual(self.dispatcher.dispatch(self.req, plan.digest, actor="op", reason="review"),
                         JobRef("marenostrum5", "700"))
        row = self.create().status(self.req)
        self.assertEqual(row["state"], "SUBMITTED")
        self.assertEqual(row["job_id"], "700")
        self.assertEqual(row["plan_digest"], plan.digest)
        self.assertFalse(self.training.owns("700"))

    def test_offline(self):
        self.policy.set(False)
        with self.assertRaisesRegex(RuntimeError, "offline policy"):
            self.dispatcher.preview(self.req)
        self.gpu_adapter.inspect.assert_not_called()
        self.gpu_adapter.submit.assert_not_called()

    def test_disabled_target_and_tpu_preflight(self):
        d = self.create(adapters={Target.MARENOSTRUM5: self.gpu_adapter})
        with self.assertRaisesRegex(ValueError, "not configured"):
            d.preview(self.req_tpu)
        self.tpu_adapter.inspect.assert_not_called()
        self.gpu_adapter.inspect.assert_not_called()
        client = Mock()
        client.get_node.return_value = {"name": "projects/project/locations/zone/nodes/node",
                                        "acceleratorType": "v5e-64", "state": "READY"}
        preflight = GoogleTPUPreflight(self.tpu, client)
        self.assertTrue(preflight.inspect()["allocation_ready"])
        self.assertFalse(preflight.capability().enabled)
        self.assertFalse(preflight.inspect()["dispatch_enabled"])

    def test_no_fallback_or_unbound_readiness(self):
        for readiness in (
            Readiness("0"*64, Capability(Target.MARENOSTRUM5, True, frozenset({Task.LARGE_EVAL}),
                                        frozenset(self.manifest["datasets"].values()))),
            Readiness(self.dispatcher.preview(self.req).digest,
                      Capability(Target.GOOGLE_TPU, True, frozenset({Task.LARGE_EVAL}),
                                 frozenset(self.manifest["datasets"].values()))),
        ):
            self.gpu_adapter.inspect.side_effect = None
            self.gpu_adapter.inspect.return_value = readiness
            with self.assertRaises(ValueError):
                self.dispatcher.preview(self.req)
        self.gpu_adapter.submit.assert_not_called()
        self.tpu_adapter.inspect.assert_not_called()

    def test_wrong_benchmark(self):
        self.gpu_adapter.inspect.side_effect = lambda p: Readiness(
            p.digest, Capability(Target.MARENOSTRUM5, True, frozenset({Task.LARGE_EVAL}),
                                 frozenset({"9"*64})))
        with self.assertRaisesRegex(ValueError, "not ready"):
            self.dispatcher.preview(self.req)

    def test_owner_and_allocation(self):
        for ident in (self.plan(2), self.plan(0, devices=1),
                      self.plan(0, minutes=61), self.plan(2, "google_tpu", 1, 32),
                      self.plan(0, "google_tpu", 1, 64)):
            with self.subTest(ident=ident), self.assertRaises(ValueError):
                self.dispatcher.preview(ident)
        self.gpu_adapter.inspect.assert_not_called()
        self.tpu_adapter.inspect.assert_not_called()

    def test_request_digest(self):
        with sqlite3.connect(self.path) as db:
            request = json.loads(db.execute("SELECT payload FROM evolution_requests WHERE id=?",
                                           (self.req,)).fetchone()[0])
            request.update(max_minutes=9, accelerator_minutes=36)
            db.execute("UPDATE evolution_requests SET payload=? WHERE id=?", (json.dumps(request), self.req))
        with self.assertRaisesRegex(ValueError, "request digest mismatch"):
            self.dispatcher.preview(self.req)
        self.gpu_adapter.inspect.assert_not_called()

    def test_full_state_only(self):
        record = dict(self.records[3], parents=[self.ids[0]])
        self.catalog.register(record["artifact"], 10, "gpfs", "/private/weights")
        cid, _ = self.reg.register(record, self.snapshots[record["snapshot"]])
        ident, _ = self.reg.plan(cid, self.spec, "marenostrum5", 10, 4)
        with self.assertRaisesRegex(ValueError, "Full-state"):
            self.dispatcher.preview(ident)

    def test_confirmation_and_attribution(self):
        reviewed = self.dispatcher.preview(self.req)
        with self.assertRaisesRegex(ValueError, "Reviewed plan changed"):
            self.dispatcher.dispatch(self.req, "0"*64, actor="op", reason="review")
        with self.assertRaisesRegex(ValueError, "attribution"):
            self.dispatcher.dispatch(self.req, reviewed.digest, actor=" ", reason="review")
        self.gpu_adapter.submit.assert_not_called()
        self.assertIsNone(self.dispatcher.status(self.req))

    def test_catalog_change_between_review_and_dispatch(self):
        reviewed = self.dispatcher.preview(self.req)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE artifacts SET locator='/gpfs/changed' WHERE sha256=?",
                       (self.nodes[0]["artifact"],))
        with self.assertRaisesRegex(ValueError, "Reviewed plan changed"):
            self.dispatcher.dispatch(self.req, reviewed.digest, actor="op", reason="review")
        self.gpu_adapter.submit.assert_not_called()

    def test_shared_budget_both_directions(self):
        self.training.reserve("train", 65, 100)
        self.training.record("train", "52")
        with self.assertRaisesRegex(ValueError, "Cumulative evaluation budget"):
            self.send()
        self.gpu_adapter.submit.assert_not_called()
        # A separate request within remaining budget is charged to the same journal.
        small = self.plan(0, minutes=5)
        self.send(small)
        view = BudgetView(self.training, self.mn5).snapshot()
        self.assertEqual(view["reserved_gpu_minutes"], 85)
        self.assertEqual(view["evaluation_reserved_gpu_minutes"], 20)
        self.assertEqual(view["remaining_gpu_minutes"], 15)
        with self.assertRaisesRegex(ValueError, "Cumulative reservation budget"):
            self.training.reserve("train2", 16, 100)

    def test_tpu_budget_is_separate(self):
        self.send(self.req_tpu)
        self.assertEqual(BudgetView(self.training, self.mn5).snapshot()["reserved_gpu_minutes"], 0)
        self.send()
        second = self.plan(2, "google_tpu", 1, 64)
        with self.assertRaisesRegex(ValueError, "Cumulative evaluation budget"):
            self.send(second)
        self.assertEqual(self.tpu_adapter.submit.call_count, 1)

    def test_uncertain_never_retries(self):
        self.gpu_adapter.submit.side_effect = RuntimeError("lost scheduler response")
        with self.assertRaisesRegex(RuntimeError, "lost scheduler"):
            self.send()
        row = self.dispatcher.status(self.req)
        self.assertEqual(row["state"], "SUBMITTING")
        self.assertIsNone(row["job_id"])
        view = BudgetView(self.training, self.mn5).snapshot()
        self.assertEqual(view["unconfirmed_gpu_minutes"], 40)
        self.assertEqual(view["evaluation_unconfirmed_gpu_minutes"], 40)
        with self.assertRaisesRegex(ValueError, "already claimed"):
            self.send()
        with self.assertRaisesRegex(ValueError, "Uncertain evaluation"):
            self.send(self.req2)
        self.assertEqual(self.gpu_adapter.submit.call_count, 1)

    def test_wrong_scheduler_receipt(self):
        self.gpu_adapter.submit.return_value = JobRef("google_tpu", "700")
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            self.send()
        self.assertEqual(self.dispatcher.status(self.req)["state"], "SUBMITTING")

    def test_duplicate_training_receipt_both_directions(self):
        self.send()
        self.training.reserve("train", 10, 100)
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.training.record("train", "700")
        self.training.record("train", "701")
        self.gpu_adapter.submit.return_value = JobRef("marenostrum5", "701")
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.send(self.req2)
        self.assertEqual(self.dispatcher.status(self.req2)["state"], "SUBMITTING")

    def test_concurrent_claim_exactly_once(self):
        plan = self.dispatcher.preview(self.req)
        barrier = threading.Barrier(2)
        def run():
            barrier.wait(timeout=5)
            try:
                return self.create().dispatch(self.req, plan.digest, actor="op", reason="review")
            except ValueError:
                return None
        with ThreadPoolExecutor(2) as pool:
            result = list(pool.map(lambda _: run(), range(2)))
        self.assertEqual(result.count(JobRef("marenostrum5", "700")), 1)
        self.assertEqual(self.gpu_adapter.submit.call_count, 1)

    def test_offline_during_preflight(self):
        plan = self.dispatcher.preview(self.req)
        def inspect(p):
            self.policy.set(False)
            return Readiness(p.digest, Capability(Target.MARENOSTRUM5, True,
                frozenset({Task.LARGE_EVAL}), frozenset(self.manifest["datasets"].values())))
        self.gpu_adapter.inspect.side_effect = inspect
        with self.assertRaisesRegex(ValueError, "Remote operations disabled"):
            self.dispatcher.dispatch(self.req, plan.digest, actor="op", reason="review")
        self.gpu_adapter.submit.assert_not_called()
        self.assertIsNone(self.dispatcher.status(self.req))

    def test_explicit_mn5_budget_and_legacy(self):
        d = self.create(mn5=replace(self.mn5, total_gpu_minutes=None))
        with self.assertRaisesRegex(ValueError, "Explicit cumulative"):
            d.preview(self.req)
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO submissions VALUES ('legacy','SUBMITTED','555')")
        with self.assertRaisesRegex(ValueError, "Legacy jobs"):
            self.send()
        self.gpu_adapter.submit.assert_not_called()

    def bundle(self, scheduler="700"):
        node = self.nodes[0]
        request = e.request(self.ids[0], node, self.spec, "marenostrum5", 10, 4)
        return {"request": request, "report": {
            "version": 1, "request": self.req, "checkpoint": self.ids[0],
            "artifact": node["artifact"], "protocol": e.protocol(self.spec),
            "target": "marenostrum5", "job_id": scheduler, "integrity_ok": True,
            "finite_ok": True, "regression_ok": True, "scores": {"math": 90, "code": 80}},
            "restore": {"version": 1, "artifact": node["artifact"], "step": node["step"],
                        "byte_integrity_verified": True, "restore_verified": True, "finite_verified": False},
            "numeric": {"version": 1, "artifact": node["artifact"], "schema": node["tensors"],
                        "elements": 3, "profiles": {"p": {"elements": 3, "nan": 0, "inf": 0,
                        "zeros": 1, "min": -1, "max": 1}}, "finite_verified": True}}

    def test_receipt_binding_does_not_approve(self):
        from services.training.evolution_journal import EvidenceJournal
        journal = EvidenceJournal(self.path)
        self.send()
        with self.assertRaisesRegex(ValueError, "receipt not confirmed"):
            journal.receive(self.bundle("701"))
        bundle = self.bundle()
        ident, new = journal.receive(bundle)
        self.assertTrue(new)
        self.assertEqual(journal.approved(), {})
        from services.training.evolution_execution import ExecutionJournal
        with self.assertRaisesRegex(ValueError, "Verified successful"):
            journal.decide(ident, "approve", actor="independent operator", reason="reviewed evidence")
        transport = Mock()
        transport.run.return_value = f"700|capibara-eval-{self.req}|COMPLETED|0:0|60|gres/gpu=4"
        ExecutionJournal(self.path, transport).reconcile(self.req, "700", actor="op", reason="accounting")
        self.assertEqual(journal.approved(), {})
        journal.decide(ident, "approve", actor="independent operator", reason="reviewed evidence")
        self.assertEqual(journal.approved(), {ident: bundle})

    def test_uncertain_receipt_cannot_ingest(self):
        from services.training.evolution_journal import EvidenceJournal
        self.gpu_adapter.submit.side_effect = RuntimeError("no response")
        with self.assertRaises(RuntimeError):
            self.send()
        with self.assertRaisesRegex(ValueError, "receipt not confirmed"):
            EvidenceJournal(self.path).receive(self.bundle())

    def test_historical_evidence_requires_new_request(self):
        from services.training.evolution_journal import EvidenceJournal
        EvidenceJournal(self.path).receive(self.bundle())
        with self.assertRaisesRegex(ValueError, "Existing evidence"):
            self.send()
        self.gpu_adapter.submit.assert_not_called()

    def test_plan_changed_during_preflight(self):
        plan = self.dispatcher.preview(self.req)
        def inspect(p):
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE artifacts SET locator='/gpfs/changed' WHERE sha256=?",
                           (self.nodes[0]["artifact"],))
            return Readiness(p.digest, Capability(Target.MARENOSTRUM5, True,
                frozenset({Task.LARGE_EVAL}), frozenset(self.manifest["datasets"].values())))
        self.gpu_adapter.inspect.side_effect = inspect
        with self.assertRaisesRegex(ValueError, "during claim"):
            self.dispatcher.dispatch(self.req, plan.digest, actor="op", reason="review")
        self.assertIsNone(self.dispatcher.status(self.req))
        self.gpu_adapter.submit.assert_not_called()

    def test_duplicate_evaluation_receipt(self):
        self.send()
        with self.assertRaisesRegex(ValueError, "Duplicate scheduler acknowledgement"):
            self.send(self.req2)
        self.assertEqual(self.dispatcher.status(self.req2)["state"], "SUBMITTING")

    def test_incompatible_main_schema_no_writes(self):
        path = self.path.parent / "legacy.db"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE evolution_checkpoints (id TEXT PRIMARY KEY, artifact TEXT, descriptor TEXT)")
            db.execute("CREATE TABLE evolution_dispatches (id TEXT PRIMARY KEY, target TEXT, job_id TEXT, payload TEXT)")
        with self.assertRaisesRegex(ValueError, "reviewed migration"):
            EvaluationDispatch(path)
        with sqlite3.connect(path) as db:
            names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(names, {"evolution_checkpoints", "evolution_dispatches"})

    def test_external_binding_blocks_claim(self):
        plan = self.dispatcher.preview(self.req)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE evolution_dispatches (id TEXT PRIMARY KEY, target TEXT, job_id TEXT, payload TEXT)")
            db.execute("INSERT INTO evolution_dispatches VALUES ('binding','marenostrum5','100','{}')")
        with self.assertRaisesRegex(ValueError, "External evaluation bindings"):
            self.dispatcher.dispatch(self.req, plan.digest, actor="op", reason="review")
        self.gpu_adapter.submit.assert_not_called()
        self.assertIsNone(self.dispatcher.status(self.req))

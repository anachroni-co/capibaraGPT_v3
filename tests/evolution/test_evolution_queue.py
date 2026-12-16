import importlib.util
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_queue import EvaluationQueue, recommend
from services.training.evolution_store import EvolutionStore
from test_evolution import fixture


class Budget:
    def __init__(self, remaining=40, legacy=0, over=False):
        self.remaining, self.legacy, self.over = remaining, legacy, over

    def snapshot(self, limit=1):
        return {"remaining_gpu_minutes": self.remaining, "legacy_unaccounted_jobs": self.legacy,
                "over_budget": self.over, "devices_per_node": 4, "max_nodes": 2, "max_minutes": 60}


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "studio.db"
        catalog = ArtifactCatalog(self.path)
        self.store = EvolutionStore(self.path)
        self.queue = EvaluationQueue(self.store)
        self.records, self.spec, _, snaps = fixture()
        for node in self.records:
            catalog.register(node["artifact"], 10, "local", "/trusted/" + node["artifact"])
        self.store.register(self.records, snaps)
        self.manifest = {"version": 1, "datasets": {"math": "a"*64, "code": "b"*64}}
        self.spec["benchmark"] = e.digest(self.manifest)
        # Load the actual router module without importing unrelated HPC runtimes.
        name = "training.hpc.compute_router"
        # Mutation harness copies the exact same source into its isolated tree.
        source = Path.cwd() / "training/hpc/compute_router.py"
        spec = importlib.util.spec_from_file_location(name, source)
        self.router = importlib.util.module_from_spec(spec)
        patcher = patch.dict(sys.modules, {name: self.router})
        patcher.start()
        self.addCleanup(patcher.stop)
        spec.loader.exec_module(self.router)
        T, Task, C = self.router.Target, self.router.Task, self.router.Capability
        self.capabilities = (C(T.MARENOSTRUM5, True, frozenset({Task.LARGE_EVAL}), frozenset({"a"*64, "b"*64})),
                             C(T.GOOGLE_TPU, True, frozenset({Task.LARGE_EVAL}), frozenset({"a"*64, "b"*64})))

    def job(self, index, minutes=10, devices=4, target="marenostrum5"):
        node = self.records[index]
        return e.request(e.checkpoint(node), node, self.spec, target, minutes, devices)

    def add(self, index, priority=50, **kwargs):
        return self.queue.enqueue(self.spec, self.job(index, **kwargs), self.manifest, priority)

    def plan(self, budget=40):
        return self.queue.plan(self.capabilities, mn5_budget_view=Budget(budget))

    def test_persistent_recommendations_and_priority(self):
        math = recommend(self.records[1], [{"protocol": self.spec, "manifest": self.manifest}])
        self.assertEqual(math[0]["matched"], ["math"])
        self.assertEqual(recommend(self.records[3], [{"protocol": self.spec, "manifest": self.manifest}]), [])
        low, high = self.add(1, 10), self.add(2, 90)
        self.assertEqual(high, self.add(2, 90))
        with self.assertRaisesRegex(ValueError, "recorded differently"):
            self.add(2, 10)
        again = EvaluationQueue(EvolutionStore(self.path))
        self.assertEqual(len(again.list()), 2)
        result = again.plan(self.capabilities, mn5_budget_view=Budget(40))
        self.assertEqual([x["id"] for x in result["items"]], [high, low])
        self.assertEqual([x["state"] for x in result["items"]], ["PLANNABLE", "BLOCKED"])
        self.assertTrue(result["advisory_only"])
        self.assertFalse(result["reserves_resources"])

    def test_manifest_and_priority_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "categories mismatch"):
            self.queue.enqueue(self.spec, self.job(1), {"version": 1, "datasets": {"math": "a"*64}})
        with self.assertRaisesRegex(ValueError, "manifest identity"):
            self.queue.enqueue(self.spec, self.job(1),
                               {"version": 1, "datasets": {"math": "c"*64, "code": "b"*64}})
        with self.assertRaisesRegex(ValueError, "priority"):
            self.add(1, True)

    def test_tpu_and_unstaged_benchmark(self):
        self.add(1, target="google_tpu")
        self.add(2)
        result = self.queue.plan(self.capabilities, mn5_budget_view=Budget(100))
        self.assertIn("TPU evaluation dispatch disabled", [r["reason"] for r in result["items"]])
        T, Task, C = self.router.Target, self.router.Task, self.router.Capability
        only_math = (C(T.MARENOSTRUM5, True, frozenset({Task.LARGE_EVAL}), frozenset({"a"*64})),)
        result = self.queue.plan(only_math, mn5_budget_view=Budget(100))
        self.assertIn("Evaluation capability or staged benchmark unavailable", [r["reason"] for r in result["items"]])

    def test_shape_and_unknown_budget(self):
        self.add(1, devices=3)
        self.add(2)
        result = self.plan(None)
        self.assertEqual({r["reason"] for r in result["items"]},
                         {"Request outside MN5 profile", "Observed budget unavailable or insufficient"})
        result = self.queue.plan(self.capabilities, mn5_budget_view=Budget(100, legacy=1))
        self.assertIsNone(result["observed_mn5_gpu_minutes"])
        self.assertEqual({r["state"] for r in result["items"]}, {"BLOCKED"})

    def test_cancel_and_binding_exclusion(self):
        req = self.add(1)
        self.queue.cancel(req)
        self.assertEqual(self.queue.list()[0]["state"], "CANCELLED")
        with self.assertRaisesRegex(ValueError, "Cancelled evaluation"):
            self.store.bind_evaluation_job(self.spec, self.job(1), "123", "a"*64)
        other = self.add(2)
        self.store.bind_evaluation_job(self.spec, self.job(2), "124", "a"*64)
        with self.assertRaisesRegex(ValueError, "cannot be cancelled"):
            self.queue.cancel(other)
        self.add(3)
        result = self.plan(1000)
        self.assertEqual(result["unreconciled_evaluation_dispatches"], 1)
        self.assertEqual(result["items"][0]["state"], "BLOCKED")

    def test_corrupt_queue_rejected(self):
        self.add(1)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE evolution_queue SET payload='{}'")
        with self.assertRaisesRegex(ValueError, "Corrupt queue record"):
            self.queue.list()

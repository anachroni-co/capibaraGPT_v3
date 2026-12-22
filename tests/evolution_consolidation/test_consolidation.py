"""Synthetic source DB with the exact main schema; migrated copy is never live."""
from contextlib import redirect_stdout, closing
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution_monitor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution_dispatch"))
import test_monitor
import test_dispatch
from services.training import evolution as e
from services.training import evolution_scheduler as scheduler
from services.training.artifact_catalog import ArtifactCatalog
from services.training.budget_view import BudgetView
from services.training.connectivity import Connectivity
from services.training.evolution_cli import main
from services.training.evolution_dispatch import EvaluationDispatch, Readiness
from services.training.evolution_journal import EvidenceJournal
from services.training.evolution_migration import preview, migrate_copy
from services.training.evolution_queue import EvaluationQueue, recommend
from services.training.evolution_registry import EvolutionRegistry, encode
from training.hpc.compute_router import Capability, Task, Target
from training.hpc.experiment_registry import ExperimentRegistry


class MigrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.source, self.dest = self.path / "legacy.db", self.path / "runtime.db"
        # Obtain a real canonical v2 manifest from the existing observation fixture.
        monitor = test_monitor.MonitorTests()
        monitor.setUp()
        self.addCleanup(monitor.doCleanups)
        monitor.stage_and_ingest()
        result = monitor.monitor.observe(monitor.ident, monitor.job, monitor.provider.checkpoints.return_value)
        self.cid = result["registered"][0]
        self.node = monitor.monitor.registry.inventory()[0][0]
        self.snapshots = monitor.monitor.registry.inventory()[1]
        self.profile = monitor.profile
        self.manifest = {"version": 1, "datasets": {"math": "8"*64}}
        self.spec = dict(monitor.protocol, benchmark=e.digest(self.manifest))
        self.job = e.request(self.cid,self.node,self.spec,"marenostrum5",10,4)
        self.rid = e.digest(self.job)
        self.second = e.request(self.cid,self.node,self.spec,"marenostrum5",5,4)
        self.rid2 = e.digest(self.second)
        ArtifactCatalog(self.source).register(self.node["artifact"], 1, "gpfs", "/private/manifest")
        self.training = ExperimentRegistry(self.source)
        self.training.reserve("training", 80, 480)
        self.training.record("training", "42")
        Connectivity(self.source).set(True)
        with sqlite3.connect(self.source) as db:
            db.executescript("""
                CREATE TABLE evolution_schema (version INTEGER PRIMARY KEY);
                INSERT INTO evolution_schema VALUES (1);
                CREATE TABLE evolution_checkpoints (id TEXT PRIMARY KEY, artifact TEXT NOT NULL UNIQUE REFERENCES artifacts(sha256), descriptor TEXT NOT NULL);
                CREATE TABLE evolution_evaluations (id TEXT PRIMARY KEY, checkpoint TEXT NOT NULL REFERENCES evolution_checkpoints(id), protocol TEXT NOT NULL,payload TEXT NOT NULL);
                CREATE TABLE evolution_rankings (id TEXT PRIMARY KEY,payload TEXT NOT NULL);
                CREATE TABLE evolution_dispatches (id TEXT PRIMARY KEY,target TEXT NOT NULL,job_id TEXT NOT NULL,payload TEXT NOT NULL, UNIQUE(target,job_id));
                CREATE TABLE evolution_queue (request_id TEXT PRIMARY KEY,id TEXT NOT NULL UNIQUE,payload TEXT NOT NULL,cancelled INTEGER NOT NULL CHECK(cancelled IN (0,1)));
                CREATE TABLE evolution_scheduler_evidence (receipt TEXT PRIMARY KEY REFERENCES evolution_evaluations(id), binding TEXT NOT NULL UNIQUE REFERENCES evolution_dispatches(id), id TEXT NOT NULL UNIQUE,payload TEXT NOT NULL);
            """)
            db.execute("INSERT INTO evolution_checkpoints VALUES (?,?,?)",(self.cid,self.node["artifact"],encode(self.node)))
            for job in (self.job, self.second):
                payload = {"version":1,"request":job,"protocol":self.spec,"manifest":self.manifest,
                           "priority":50,"matched":["math"]}
                db.execute("INSERT INTO evolution_queue VALUES (?,?,?,0)",(e.digest(job),e.digest(payload),encode(payload)))
            report = {"version":1,"request":self.rid,"checkpoint":self.cid,"artifact":self.node["artifact"],
                      "protocol":e.protocol(self.spec),"target":"marenostrum5","job_id":"99",
                      "integrity_ok":True,"finite_ok":True,"regression_ok":True,"scores":{"math":90}}
            payload = {"request":self.job,"protocol":self.spec,"report":report,"approved_digest":e.digest(report)}
            self.receipt = e.digest(payload)
            db.execute("INSERT INTO evolution_evaluations VALUES (?,?,?,?)",(self.receipt,self.cid,e.protocol(self.spec),encode(payload)))
            binding = scheduler.binding_for(self.job,"99","a"*64)
            bid = e.digest(binding)
            db.execute("INSERT INTO evolution_dispatches VALUES (?,?,?,?)",(bid,"marenostrum5","99",encode(binding)))
            proof = {"version":1,"binding":bid,"receipt":self.receipt,"report":e.digest(report),
                     "accounting":{"target":"marenostrum5","job_id":"99","job_name":scheduler.job_name(self.rid),
                                   "state":"COMPLETED","exit_code":"0:0"},"observed_at":"2026-01-01T00:00:00Z"}
            db.execute("INSERT INTO evolution_scheduler_evidence VALUES (?,?,?,?)",(self.receipt,bid,e.digest(proof),encode(proof)))
            ranking = {"version":1,"receipts":[self.receipt],"projection":{}}
            db.execute("INSERT INTO evolution_rankings VALUES (?,?)",(e.digest(ranking),encode(ranking)))

    def copy(self):
        p = preview(self.source,self.snapshots)
        return migrate_copy(self.source,self.dest,self.snapshots,p["review_digest"])

    def rows(self, path, table):
        with closing(sqlite3.connect(path)) as db:
            return db.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()

    def test_exact_copy_preserves_history_no_promotion(self):
        p = preview(self.source,self.snapshots)
        self.assertEqual(p["checkpoints"],[self.cid])
        self.assertEqual(set(p["requests"]),{self.rid,self.rid2})
        self.assertEqual(p["historical_reports"],1)
        self.assertEqual(p["historical_accounting"],1)
        self.assertTrue(p["external_budget_reconciliation_required"])
        self.assertFalse(self.dest.exists())
        result = self.copy()
        self.assertEqual(result["approved_runtime_bundles"],0)
        self.assertEqual(self.rows(self.source,"evolution_schema"),[(1,)])
        self.assertEqual(self.rows(self.dest,"evolution_schema"),[(2,)])
        self.assertTrue(Connectivity(self.source).enabled())
        self.assertFalse(Connectivity(self.dest).enabled())
        self.assertEqual(self.dest.stat().st_mode & 0o777, 0o600)
        registry = EvolutionRegistry(self.dest)
        self.assertEqual(registry.inventory(),([self.node],self.snapshots))
        for table in ("evolution_evaluations","evolution_rankings","evolution_dispatches",
                      "evolution_scheduler_evidence","evolution_queue","reservations","submissions"):
            self.assertEqual(self.rows(self.source,table),self.rows(self.dest,table))
        self.assertEqual(EvidenceJournal(self.dest).approved(),{})
        queue = {r["id"]:r["state"] for r in EvaluationQueue(registry).list()}
        self.assertEqual(queue,{self.rid:"LEGACY_BOUND",self.rid2:"QUEUED"})
        view = BudgetView(ExperimentRegistry(self.dest),self.profile).snapshot()
        self.assertEqual(view["reserved_gpu_minutes"],80)
        self.assertIsNone(view["remaining_gpu_minutes"])
        self.assertEqual(view["legacy_unaccounted_evaluations"],1)
        with self.assertRaisesRegex(ValueError,"External evaluation bindings"):
            ExperimentRegistry(self.dest).reserve("another",20,480)
        with self.assertRaisesRegex(ValueError,"External evaluation bindings"):
            EvaluationDispatch(self.dest)

    def test_missing_snapshot_and_extra(self):
        for snapshots in ({},dict(self.snapshots, **{"0"*64:{}})):
            with self.assertRaises(ValueError):
                preview(self.source,snapshots)
        self.assertFalse(self.dest.exists())

    def test_review_changed_no_destination(self):
        p = preview(self.source,self.snapshots)
        with sqlite3.connect(self.source) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        with self.assertRaisesRegex(ValueError,"Reviewed migration changed"):
            migrate_copy(self.source,self.dest,self.snapshots,p["review_digest"])
        self.assertFalse(self.dest.exists())

    def test_existing_destination_never_overwritten(self):
        p = preview(self.source,self.snapshots)
        self.dest.write_text("sentinel")
        with self.assertRaisesRegex(ValueError,"New destination"):
            migrate_copy(self.source,self.dest,self.snapshots,p["review_digest"])
        self.assertEqual(self.dest.read_text(),"sentinel")

    def test_corrupt_report(self):
        with sqlite3.connect(self.source) as db:
            db.execute("UPDATE evolution_evaluations SET payload=json_set(payload,'$.report.scores.math',99)")
        with self.assertRaisesRegex(ValueError,"Legacy report identity"):
            preview(self.source,self.snapshots)

    def test_corrupt_ranking(self):
        with sqlite3.connect(self.source) as db:
            db.execute("UPDATE evolution_rankings SET payload=json_set(payload,'$.version',2)")
        with self.assertRaisesRegex(ValueError,"Legacy ranking digest"):
            preview(self.source,self.snapshots)

    def test_corrupt_queue(self):
        with sqlite3.connect(self.source) as db:
            db.execute("UPDATE evolution_queue SET payload=json_set(payload,'$.priority',10)")
        with self.assertRaisesRegex(ValueError,"Corrupt queue"):
            preview(self.source,self.snapshots)

    def test_corrupt_accounting(self):
        with sqlite3.connect(self.source) as db:
            db.execute("UPDATE evolution_scheduler_evidence SET payload=json_set(payload,'$.observed_at','tampered')")
        with self.assertRaisesRegex(ValueError,"Legacy scheduler observation corrupt"):
            preview(self.source,self.snapshots)

    def test_legacy_registry_cannot_open_without_migration(self):
        with self.assertRaisesRegex(ValueError,"reviewed migration"):
            EvolutionRegistry(self.source)
        with sqlite3.connect(self.source) as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='evolution_requests'").fetchone())

    def test_cli_migration(self):
        f = self.path/"snapshots.json"
        f.write_text(json.dumps(self.snapshots))
        with redirect_stdout(io.StringIO()) as out:
            main(["migration-preview",str(self.source),str(f)])
        digest = json.loads(out.getvalue())["review_digest"]
        with redirect_stdout(io.StringIO()) as out:
            main(["migration-copy",str(self.source),str(self.dest),str(f),"--reviewed-digest",digest])
        self.assertFalse(json.loads(out.getvalue())["remote_enabled"])
        self.assertTrue(self.dest.exists())

    def test_legacy_report_without_binding_not_rerunnable(self):
        with sqlite3.connect(self.source) as db:
            db.execute("DELETE FROM evolution_scheduler_evidence")
            db.execute("DELETE FROM evolution_dispatches")
        self.copy()
        registry = EvolutionRegistry(self.dest)
        queue = EvaluationQueue(registry)
        self.assertEqual({r["id"]:r["state"] for r in queue.list()}[self.rid],"LEGACY_EVIDENCE")
        Connectivity(self.dest).set(True)
        adapter = Mock()
        d = EvaluationDispatch(self.dest, adapters={Target.MARENOSTRUM5:adapter}, mn5=self.profile)
        with self.assertRaisesRegex(ValueError,"Historical evaluation"):
            d.preview(self.rid)
        adapter.inspect.assert_not_called()


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.f = test_dispatch.DispatchTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def test_manifest_required_and_all_datasets(self):
        f = self.f
        request = f.reg.plan(f.ids[0],f.spec,"marenostrum5",7,4)[0]
        with self.assertRaisesRegex(ValueError,"queue entry required"):
            f.dispatcher.preview(request)
        plan = f.dispatcher.preview(f.req)
        f.gpu_adapter.inspect.side_effect = lambda p: Readiness(
            p.digest,Capability(Target.MARENOSTRUM5,True,frozenset({Task.LARGE_EVAL}),
                              frozenset({f.manifest["datasets"][sorted(f.manifest["datasets"])[0]]})))
        with self.assertRaisesRegex(ValueError,"benchmark not ready"):
            f.dispatcher.dispatch(f.req,plan.digest,actor="op",reason="review")
        self.assertIsNone(f.dispatcher.status(f.req))

    def test_cancel_before_claim_and_idempotent(self):
        f = self.f
        plan = f.dispatcher.preview(f.req)
        f.queue.cancel(f.req)
        with self.assertRaisesRegex(ValueError,"Cancelled evaluation"):
            f.dispatcher.dispatch(f.req,plan.digest,actor="op",reason="review")
        self.assertEqual(f.plan(0),f.req)
        self.assertEqual({r["id"]:r["state"] for r in f.queue.list()}[f.req],"CANCELLED")
        f.gpu_adapter.submit.assert_not_called()

    def test_cancel_during_inspection(self):
        f = self.f
        plan = f.dispatcher.preview(f.req)
        def inspect(p):
            f.queue.cancel(f.req)
            return Readiness(p.digest,Capability(Target.MARENOSTRUM5,True,frozenset({Task.LARGE_EVAL}),
                                              frozenset(f.manifest["datasets"].values())))
        f.gpu_adapter.inspect.side_effect = inspect
        with self.assertRaisesRegex(ValueError,"Cancelled evaluation"):
            f.dispatcher.dispatch(f.req,plan.digest,actor="op",reason="review")
        f.gpu_adapter.submit.assert_not_called()

    def test_claim_state_and_budget_forecast(self):
        f = self.f
        caps = (Capability(Target.MARENOSTRUM5,True,frozenset({Task.LARGE_EVAL}),
                           frozenset(f.manifest["datasets"].values())),)
        view = BudgetView(f.training,f.mn5)
        before = f.queue.plan(caps,mn5_budget_view=view)
        self.assertEqual(before["projected_mn5_gpu_minutes"],20)
        self.assertEqual(view.snapshot()["reserved_gpu_minutes"],0)
        f.send()
        with self.assertRaisesRegex(ValueError,"Bound evaluation"):
            f.queue.cancel(f.req)
        self.assertEqual({r["id"]:r["state"] for r in f.queue.list()}[f.req],"SUBMITTED")
        after = f.queue.plan(caps,mn5_budget_view=view)
        self.assertEqual(after["observed_mn5_gpu_minutes"],60)
        self.assertEqual(after["projected_mn5_gpu_minutes"],20)
        self.assertTrue(after["advisory_only"])
        self.assertFalse(after["reserves_resources"])

    def test_uncertain_blocks_forecast(self):
        f = self.f
        f.gpu_adapter.submit.side_effect = RuntimeError("lost ack")
        with self.assertRaises(RuntimeError):
            f.send()
        self.assertEqual({r["id"]:r["state"] for r in f.queue.list()}[f.req],"SUBMITTING")
        with self.assertRaisesRegex(ValueError,"Bound evaluation"):
            f.queue.cancel(f.req)
        result = f.queue.plan((),mn5_budget_view=BudgetView(f.training,f.mn5))
        self.assertIsNone(result["observed_mn5_gpu_minutes"])
        self.assertTrue(all(i["state"]=="BLOCKED" for i in result["items"]))

    def test_manifest_and_queue_identity(self):
        f = self.f
        row = f.queue.list()[0]
        bad = {"version":1,"datasets":dict(f.manifest["datasets"],math="0"*64)}
        with self.assertRaisesRegex(ValueError,"manifest identity mismatch"):
            f.queue.enqueue(f.spec,row["request"],bad)
        with self.assertRaisesRegex(ValueError,"already recorded differently"):
            f.queue.enqueue(f.spec,row["request"],f.manifest,99)
        with sqlite3.connect(f.path) as db:
            db.execute("UPDATE evolution_queue SET payload=json_set(payload,'$.priority',0)")
        with self.assertRaisesRegex(ValueError,"Corrupt queue"):
            f.queue.list()

    def test_recommend_and_job_name(self):
        f = self.f
        result = recommend(f.nodes[1],[{"protocol":f.spec,"manifest":f.manifest}])
        self.assertEqual(result[0]["matched"],["math"])
        plan = f.dispatcher.preview(f.req).data()
        self.assertEqual(plan["scheduler_name"],scheduler.job_name(f.req))
        self.assertEqual(plan["manifest"],f.manifest)

    def test_read_only_scheduler_parser(self):
        f = self.f
        transport = Mock()
        transport.run.return_value = f"700|{scheduler.job_name(f.req)}|COMPLETED|0:0\n"
        self.assertEqual(scheduler.completed_slurm(transport,"700",f.req)["state"],"COMPLETED")
        transport.run.return_value = "700|unrelated|COMPLETED|0:0\n"
        with self.assertRaisesRegex(ValueError,"request identity"):
            scheduler.completed_slurm(transport,"700",f.req)

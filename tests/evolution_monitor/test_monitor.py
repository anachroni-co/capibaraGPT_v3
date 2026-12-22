"""Existing HTTP monitoring + real ephemeral SQLite; simulated provider only."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from services.training import evolution as e
from services.training.api import create_app
from services.training.app import app_factory
from services.training.artifact_catalog import ArtifactCatalog
from services.training.connectivity import Connectivity
from services.training.evolution_cli import main
from services.training.evolution_monitor import EvolutionMonitor, ReviewedDescriptors
from services.training.experiment_service import ExperimentStore
from services.training.registry_export_v2 import checkpoint_observation, export_v2
from services.training.runtime_evidence import RuntimeEvidenceStore
from services.training.schemas import ExperimentRequest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef


class MonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "studio.db"
        self.store = ExperimentStore(self.path)
        self.catalog = ArtifactCatalog(self.path)
        self.runtime = RuntimeEvidenceStore(self.path)
        self.spec = ExperimentRequest(dataset_id="d" * 64).model_dump()
        self.ident = self.store.create(self.spec)["id"]
        self.store.claim(self.ident)
        self.store.submitted(self.ident, "42")
        self.job = JobRef("marenostrum5", "42")
        self.policy = Connectivity(self.path)
        self.policy.set(True)
        self.profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python",
                                     "/runs", 2, 60, 16, 128, 480)
        self.protocol = {"version": 1, "benchmark": "a" * 64, "evaluator": "b" * 64,
                         "hardware": "c" * 64, "objectives": {"math": {"minimum": 60, "weight": 1}}}
        self.config = {"evaluation": {"spec": self.protocol, "target": "marenostrum5",
                                      "max_minutes": 10, "devices": 4}}
        self.monitor = EvolutionMonitor(self.store, self.runtime, self.config)
        self.inbox = self.monitor.reviewed
        self.descriptor = {"version": 1, "experiment": self.ident, "attempt": 1, "step": 20,
                           "artifact": "a" * 64, "architecture": "capibara", "parameters": 1000,
                           "config": "b" * 64, "tokenizer": "c" * 64, "tensors": "e" * 64,
                           "dataset": self.spec["dataset_id"], "source": "f" * 40,
                           "kind": "full_state", "purposes": ["math"], "parents": [], "operation": "train"}
        self.catalog.register(self.descriptor["artifact"], 1, "gpfs", "/private/manifest")
        self.provider = Mock()
        self.provider.name = "marenostrum5"
        self.provider.checkpoints.return_value = [{"step": 20, "metadata_present": True, "restore_verified": False}]
        self.provider.logs.return_value = ""
        self.provider.accounting.return_value = None
        self.headers = {"Authorization": "Bearer " + "x" * 40}
        self.url = "/experiments/" + self.ident
        self.client = self.make_client(self.monitor)

    def make_client(self, monitor):
        app = create_app(token="x" * 40, store=self.store, profile=self.profile, datasets={},
                         provider_factory=lambda _: self.provider, connectivity=self.policy,
                         runtime_evidence=self.runtime, evolution_monitor=monitor)
        client = TestClient(app)
        self.addCleanup(client.close)
        return client

    def ingest_runtime(self, attempt=1, job="42", *, clean=True):
        runtime = {"python": "3.11.5", "packages": {k: None for k in
                   ("jax", "jaxlib", "flax", "optax", "numpy", "orbax-checkpoint")},
                   "platform": "gpu", "process_count": 1, "local_devices": 4,
                   "global_devices": 4, "device_kinds": ["simulated GPU"]}
        requested = {k: v for k, v in self.spec.items() if k not in ("dataset_id", "nodes", "minutes")}
        record = {"schema_version": "1.1", "source": {"sha": "f" * 40, "worktree_clean": clean},
                  "dataset_sha256": "1" * 64, "dataset_digest_scope": "selected_token_shards_v1",
                  "dataset_manifest_sha256": self.spec["dataset_id"], "tokenizer_sha256": "c" * 64,
                  "runtime": runtime, "runtime_sha256": e.digest(runtime),
                  "specification": dict(requested, platform="gpu", devices_per_node=4),
                  "model_config_sha256": "b" * 64, "provenance_status": "runtime_observed_not_attested"}
        return self.runtime.ingest(self.ident, attempt, job, json.dumps(
            {"kind": "runtime_provenance", "record": record, "sha256": e.digest(record)}))

    def poll(self):
        response = self.client.get(self.url + "/checkpoints", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("evolution", response.json())
        return response.json()["evolution"]

    def counts(self):
        with sqlite3.connect(self.path) as db:
            return tuple(db.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                         for table in ("evolution_checkpoints", "evolution_requests"))

    def stage_and_ingest(self):
        self.inbox.stage(self.descriptor)
        self.ingest_runtime()

    def recovery(self, parent_id, **changes):
        self.store.observe(self.ident, "42", "FAILED")
        self.store.claim_recovery(self.ident, 20)
        self.store.recovery_submitted(self.ident, "43")
        self.ingest_runtime(2, "43")
        child = dict(self.descriptor, artifact="9" * 64, attempt=2, step=40,
                     operation="resume", parents=[parent_id])
        child.update(changes)
        self.catalog.register(child["artifact"], 1, "gpfs", "/private/child")
        self.inbox.stage(child)
        self.provider.checkpoints.return_value = [{"step": 40, "metadata_present": True}]
        return child

    def test_stage_replay_and_conflict(self):
        self.assertTrue(self.inbox.stage(self.descriptor))
        self.assertFalse(self.inbox.stage(self.descriptor))
        with self.assertRaisesRegex(ValueError, "Conflicting reviewed"):
            self.inbox.stage(dict(self.descriptor, purposes=["code"]))
        self.assertEqual(self.counts(), (0, 0))

    def test_stage_catalog_and_attempt(self):
        with self.assertRaisesRegex(ValueError, "Artifact not catalogued"):
            self.inbox.stage(dict(self.descriptor, artifact="8" * 64))
        with self.assertRaisesRegex(ValueError, "Confirmed attempt"):
            self.inbox.stage(dict(self.descriptor, attempt=2))
        with self.assertRaisesRegex(ValueError, "without snapshot"):
            self.inbox.stage(dict(self.descriptor, snapshot="0" * 64))

    def test_stage_artifact_alias(self):
        self.inbox.stage(self.descriptor)
        with self.assertRaisesRegex(ValueError, "Artifact already staged"):
            self.inbox.stage(dict(self.descriptor, step=40))

    def test_stage_cli(self):
        f = self.path.parent / "review.json"
        f.write_text(json.dumps(self.descriptor))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["stage-descriptor", str(self.path), str(f)])
        self.assertEqual(json.loads(out.getvalue()), {"staged": True})
        self.assertEqual(self.counts(), (0, 0))

    def test_authentication_and_offline(self):
        self.stage_and_ingest()
        self.assertEqual(self.client.get(self.url + "/checkpoints").status_code, 401)
        self.assertEqual(self.client.post(self.url + "/evolution/reconcile").status_code, 401)
        self.policy.set(False)
        self.assertEqual(self.client.get(self.url + "/checkpoints", headers=self.headers).status_code, 409)
        self.assertEqual(self.client.post(self.url + "/evolution/reconcile", headers=self.headers).status_code, 409)
        self.provider.checkpoints.assert_not_called()
        self.assertEqual(self.counts(), (0, 0))

    def test_disabled_legacy_contract(self):
        self.stage_and_ingest()
        client = self.make_client(None)
        response = client.get(self.url + "/checkpoints", headers=self.headers)
        self.assertEqual(response.json(), {"checkpoints": self.provider.checkpoints.return_value, "restore_verified": False})
        self.assertEqual(client.post(self.url + "/evolution/reconcile", headers=self.headers).status_code, 409)
        self.assertEqual(self.counts(), (0, 0))

    def test_marker_without_review(self):
        self.ingest_runtime()
        result = self.poll()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["pending"], [{"attempt": 1, "step": 20, "reason": "reviewed_descriptor_missing"}])
        self.assertEqual(self.counts(), (0, 0))

    def test_missing_managed_runtime(self):
        self.inbox.stage(self.descriptor)
        result = self.poll()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["pending"][0]["reason"], "managed_runtime_missing")
        self.assertEqual(self.counts(), (0, 0))
        self.ingest_runtime()
        self.assertEqual(len(self.poll()["registered"]), 1)

    def test_dirty_source_remains_pending(self):
        self.inbox.stage(self.descriptor)
        self.ingest_runtime(clean=False)
        result = self.poll()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["pending"][0]["reason"], "runtime_source_unpinned")
        self.assertEqual(self.counts(), (0, 0))

    def test_unobserved_and_non_metadata(self):
        self.stage_and_ingest()
        self.provider.checkpoints.return_value = [{"step": 40, "metadata_present": True},
                                                   {"step": 20, "metadata_present": False}]
        result = self.poll()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["pending"], [{"attempt": 1, "step": 40, "reason": "reviewed_descriptor_missing"}])
        self.assertEqual(self.counts(), (0, 0))

    def test_poll_replay_and_new_snapshot(self):
        self.stage_and_ingest()
        first = self.poll()
        self.provider.checkpoints.assert_called_once_with(self.job)
        self.store.observe(self.ident, "42", "RUNNING")
        second = self.poll()
        self.assertNotEqual(first["snapshot"], second["snapshot"])
        self.assertEqual(len(first["registered"]), 1)
        self.assertEqual(second["registered"], [])
        self.assertEqual(second["existing"], first["registered"])
        self.assertEqual(second["requests"], first["requests"])
        self.assertEqual(self.counts(), (1, 1))
        self.assertFalse(first["promotion_authorized"])
        self.assertFalse(first["submission_authorized"])
        self.provider.logs.assert_not_called()
        self.provider.accounting.assert_not_called()
        self.provider.submit.assert_not_called()
        self.provider.submit_recovery.assert_not_called()
        records, _ = self.monitor.registry.inventory()
        self.assertEqual(records[0]["purposes"], ["math"])

    def test_no_plan_without_config(self):
        self.stage_and_ingest()
        monitor = EvolutionMonitor(self.store, self.runtime, {})
        r = monitor.observe(self.ident, self.job, self.provider.checkpoints.return_value)
        self.assertEqual(len(r["registered"]), 1)
        self.assertEqual(r["requests"], [])
        self.assertEqual(self.counts(), (1, 0))

    def test_wrong_runtime_identity(self):
        self.inbox.stage(dict(self.descriptor, tokenizer="9" * 64))
        self.ingest_runtime()
        self.assertEqual(self.poll()["status"], "rejected")
        self.assertEqual(self.counts(), (0, 0))

    def test_recovery_exact_parent(self):
        self.stage_and_ingest()
        parent = self.poll()["registered"][0]
        self.recovery(parent)
        child = self.poll()["registered"][0]
        records, _ = self.monitor.registry.inventory()
        self.assertEqual(e.lineage(records)[1][child], frozenset({parent}))
        self.assertEqual(self.counts(), (2, 2))

    def test_wrong_recovery_parent(self):
        self.stage_and_ingest()
        parent = self.poll()["registered"][0]
        self.recovery(parent, operation="train", parents=[])
        self.assertEqual(self.poll()["status"], "rejected")
        self.assertEqual(self.counts(), (1, 1))

    def test_recovery_parent_must_match_source_step(self):
        self.stage_and_ingest()
        parent = self.poll()["registered"][0]
        # An alternative published checkpoint is not the actual recovery source.
        other = dict(self.descriptor, artifact="7" * 64, step=10)
        self.catalog.register(other["artifact"], 1, "gpfs", "/private/other")
        self.inbox.stage(other)
        self.provider.checkpoints.return_value = [{"step": 20, "metadata_present": True},
                                                   {"step": 10, "metadata_present": True}]
        other_id = self.monitor.observe(self.ident, self.job, self.provider.checkpoints.return_value)["registered"][0]
        self.assertNotEqual(parent, other_id)
        self.recovery(other_id)
        self.assertEqual(self.poll()["status"], "rejected")
        self.assertEqual(self.counts(), (2, 2))

    def test_missing_recovery_parent(self):
        self.recovery("6" * 64)
        self.assertEqual(self.poll()["pending"][0]["reason"], "recovery_parent_not_registered")
        self.assertEqual(self.counts(), (0, 0))

    def test_stale_job_read(self):
        self.stage_and_ingest()
        self.recovery("6" * 64)
        with self.assertRaisesRegex(ValueError, "latest attempt"):
            self.monitor.observe(self.ident, self.job, [{"step": 20, "metadata_present": True}])
        self.assertEqual(self.counts(), (0, 0))

    def test_historical_backfill(self):
        self.stage_and_ingest()
        self.recovery("6" * 64)
        self.provider.checkpoints.side_effect = lambda job: [{"step": 20 if job.scheduler_id == "42" else 40,
                                                              "metadata_present": True}]
        response = self.client.post(self.url + "/evolution/reconcile", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["registered"]), 1)
        self.assertEqual(response.json()["pending"], [{"attempt": 2, "step": 40, "reason": "recovery_parent_not_registered"}])
        self.assertEqual(self.counts(), (1, 1))
        self.provider.submit.assert_not_called()

    def test_backfill_unavailable_inventory(self):
        self.stage_and_ingest()
        self.provider.checkpoints.side_effect = OSError("private")
        r = self.client.post(self.url + "/evolution/reconcile", headers=self.headers).json()
        self.assertEqual(r["unavailable_attempts"], [1])
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(self.counts(), (0, 0))

    def test_untrusted_http_payload_ignored(self):
        self.ingest_runtime()
        response = self.client.post(self.url + "/evolution/reconcile", headers=self.headers,
                                    json={"descriptor": self.descriptor, "evaluation": self.config["evaluation"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["pending"][0]["reason"], "reviewed_descriptor_missing")
        self.assertEqual(self.counts(), (0, 0))

    def test_snapshot_digest_and_marker_claims(self):
        self.stage_and_ingest()
        runtime = self.runtime.list(self.ident)[0]
        markers = [{"step": 20, "metadata_present": True, "restore_verified": True, "sha256": "1" * 64}]
        observation = checkpoint_observation(self.job, 1, markers, runtime)
        self.assertEqual(observation["checkpoints"], [{"step": 20, "metadata_present": True,
                                                       "restore_verified": False, "sha256": None}])
        envelope = export_v2(self.store.get(self.ident), self.store.attempts(self.ident),
                             "marenostrum5", [observation])
        bad = dict(envelope, sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "snapshot digest"):
            self.monitor.reconcile_snapshot(bad)
        self.assertEqual(self.counts(), (0, 0))

    def test_monitor_failure_preserves_legacy_inventory(self):
        with patch.object(self.monitor, "observe", side_effect=sqlite3.OperationalError("/private/db")):
            response = self.client.get(self.url + "/checkpoints", headers=self.headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["checkpoints"], self.provider.checkpoints.return_value)
            self.assertEqual(response.json()["evolution"]["status"], "unavailable")
            self.assertNotIn("/private/db", response.text)

    def test_concurrent_ticks_replay(self):
        self.stage_and_ingest()
        markers = self.provider.checkpoints.return_value
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.monitor.observe(self.ident, self.job, markers), range(2)))
        self.assertEqual(sum(len(r["registered"]) for r in results), 1)
        self.assertEqual(sum(len(r["existing"]) for r in results), 1)
        self.assertEqual(results[0]["requests"], results[1]["requests"])
        self.assertEqual(self.counts(), (1, 1))

    def test_invalid_server_configuration(self):
        for config in ({"enabled": True}, {"evaluation": {**self.config["evaluation"], "max_minutes": 1441}},
                       {"evaluation": {**self.config["evaluation"], "target": "local_cpu"}}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    EvolutionMonitor(self.store, self.runtime, config)
        other = RuntimeEvidenceStore(self.path.parent / "other.db")
        with self.assertRaisesRegex(ValueError, "Canonical runtime evidence"):
            EvolutionMonitor(self.store, other, {})

    def test_production_factory_opt_in(self):
        self.stage_and_ingest()
        config = self.path.parent / "profile.json"
        config.write_text(json.dumps({"studio_db": str(self.path), "cluster": asdict(self.profile),
                                      "ssh_alias": "test-ci", "evolution_monitor": self.config}))
        with patch.dict("os.environ", {"CAPIBARA_TRAINING_PROFILE": str(config),
                                       "CAPIBARA_TRAINING_TOKEN": "x" * 40,
                                       "CAPIBARA_CODESPACES_CLIENT": "0", "CODESPACES": "false"}):
            with patch("services.training.app.MareNostrumProvider", return_value=self.provider):
                with TestClient(app_factory()) as client:
                    result = client.get(self.url + "/checkpoints", headers=self.headers).json()
                    self.assertIn("evolution", result)
                    self.assertEqual(len(result["evolution"]["registered"]), 1)
        self.assertEqual(self.counts(), (1, 1))


if __name__ == "__main__":
    unittest.main()

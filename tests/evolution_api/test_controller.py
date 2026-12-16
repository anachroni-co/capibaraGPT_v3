"""Actual FastAPI routes and SQLite journal; no remote transport."""
import copy
import json
import sqlite3
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution_journal"))
import test_journal
from services.training import evolution as e
from services.training.api import create_app
from services.training.app import app_factory
from services.training.connectivity import Connectivity
from services.training.evolution_view import EvolutionView
from services.training.experiment_service import ExperimentStore
from training.hpc.cluster_config import ClusterConfig


class ControllerTests(unittest.TestCase):
    def setUp(self):
        fixture = test_journal.JournalTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.path = fixture.path
        self.journal = fixture.journal
        self.journal.receive(fixture.bundle)
        self.bundle = fixture.ident
        self.node = fixture.bundle["request"]["checkpoint"]
        self.spec = test_journal.test_evidence.fixture()[1]
        self.payload = {"protocol": self.spec, "selected_bundles": {self.node: self.bundle}}
        self.provider = Mock()
        self.provider.name = "marenostrum5"
        self.profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python",
                                     "/runs", 2, 60, 16, 128, 480)
        self.store = ExperimentStore(self.path)
        self.policy = Connectivity(self.path)
        self.token = "x" * 40
        self.headers = {"Authorization": "Bearer " + self.token}
        self.view = EvolutionView(self.path)
        self.client = self.make_client(self.view)

    def make_client(self, view):
        app = create_app(token=self.token, store=self.store, profile=self.profile,
                         datasets={}, provider_factory=lambda _: self.provider,
                         connectivity=self.policy, evolution_view=view)
        client = TestClient(app)
        self.addCleanup(client.close)
        return client

    def approve(self):
        self.journal.decide(self.bundle, "approve", actor="operator", reason="review")

    def get(self, url="/evolution/checkpoints"):
        return self.client.get(url, headers=self.headers)

    def rank(self, payload=None):
        return self.client.post("/evolution/rank", headers=self.headers,
                                json=self.payload if payload is None else payload)

    def test_authentication(self):
        for headers in ({}, {"Authorization": "Bearer " + "y" * 40}):
            self.assertEqual(self.client.get("/evolution/checkpoints", headers=headers).status_code, 401)
            self.assertEqual(self.client.post("/evolution/rank", headers=headers, json=self.payload).status_code, 401)

    def test_disabled(self):
        client = self.make_client(None)
        self.assertEqual(client.get("/evolution/checkpoints", headers=self.headers).status_code, 409)
        self.assertEqual(client.post("/evolution/rank", headers=self.headers, json=self.payload).status_code, 409)

    def test_inventory(self):
        self.approve()
        response = self.get()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["protocols"], {e.protocol(self.spec): self.spec})
        self.assertFalse(result["promotion_authorized"])
        self.assertFalse(result["submission_authorized"])
        item = result["checkpoints"][0]
        self.assertEqual(item["id"], self.node)
        self.assertEqual(item["roots"], [self.node])
        self.assertEqual(item["descriptor"]["purposes"], ["general"])
        self.assertEqual(item["approved_bundles"], [
            {"digest": self.bundle, "protocol": e.protocol(self.spec), "target": "marenostrum5"}])
        self.assertEqual(set(item), {"id", "descriptor", "roots", "approved_bundles"})
        self.assertNotIn("/checkpoints/one", response.text)
        self.assertNotIn("job_id", response.text)
        self.assertNotIn("reason", response.text)

    def test_pagination(self):
        self.approve()
        page = self.get("/evolution/checkpoints?limit=1&offset=1").json()
        self.assertEqual(page["checkpoints"], [])
        self.assertEqual(page["protocols"], {})
        self.assertEqual(self.get("/evolution/checkpoints?limit=101").status_code, 422)
        self.assertEqual(self.get("/evolution/checkpoints?offset=-1").status_code, 422)

    def test_pending_and_revoked(self):
        page = self.get().json()
        self.assertEqual(page["checkpoints"][0]["approved_bundles"], [])
        self.assertEqual(page["protocols"], {})
        self.assertEqual(self.rank().status_code, 422)
        self.approve()
        self.assertEqual(self.rank().status_code, 200)
        self.journal.decide(self.bundle, "revoke", actor="operator", reason="review")
        page = self.get().json()
        self.assertEqual(page["checkpoints"][0]["approved_bundles"], [])
        self.assertEqual(page["protocols"], {})
        self.assertEqual(self.rank().status_code, 422)

    def test_strict_rank_offline_no_side_effects(self):
        self.approve()
        history = self.journal.history(self.bundle)
        self.assertFalse(self.policy.enabled())
        response = self.rank()
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertFalse(result["submission_authorized"])
        self.assertFalse(result["promotion_authorized"])
        ranking = result["ranking"]
        self.assertEqual(ranking["approved_bundles"], self.payload["selected_bundles"])
        self.assertEqual(ranking["cohorts"][0]["champions"]["math"], self.node)
        self.assertEqual(ranking["cohorts"][0]["pareto"], [self.node])
        self.assertEqual(self.journal.history(self.bundle), history)
        self.assertEqual(self.provider.mock_calls, [])

    def test_no_implicit_selection(self):
        self.approve()
        result = self.rank({"protocol": self.spec, "selected_bundles": {}}).json()["ranking"]
        self.assertEqual(result["approved_bundles"], {})
        self.assertEqual(result["cohorts"], [])
        self.assertEqual(result["unevaluated"], [self.node])

    def test_invalid_selection(self):
        self.approve()
        for selected in ([self.bundle], {self.node: []}, {self.node: "bad"},
                         {"9" * 64: self.bundle}, {self.node: "8" * 64}):
            with self.subTest(selected=selected):
                self.assertEqual(self.rank({"protocol": self.spec, "selected_bundles": selected}).status_code, 422)
        other = copy.deepcopy(self.spec)
        other["benchmark"] = "9" * 64
        self.assertEqual(self.rank({"protocol": other, "selected_bundles": self.payload["selected_bundles"]}).status_code, 422)

    def test_no_request_database_or_bypass(self):
        self.approve()
        for key, value in (("database", str(self.path)), ("approved_digests", [self.bundle]),
                           ("evidence", {}), ("promote", True)):
            self.assertEqual(self.rank({**self.payload, key: value}).status_code, 422)
        self.assertEqual(self.rank({"protocol": self.spec}).status_code, 422)
        for action in ("approve", "revoke", "promote", "dispatch"):
            self.assertEqual(self.client.post("/evolution/" + action, headers=self.headers, json={}).status_code, 404)

    def test_selection_limit(self):
        # The real ranker must not be invoked for an oversized preview.
        selected = {f"{i:064x}": self.bundle for i in range(101)}
        with patch("services.training.evolution_view.rank_registered", return_value={}) as rank:
            self.assertEqual(self.rank({"protocol": self.spec, "selected_bundles": selected}).status_code, 422)
            rank.assert_not_called()

    def test_database_error_redacted(self):
        with patch.object(self.view.registry, "inventory", side_effect=sqlite3.OperationalError("/private/db")):
            response = self.get()
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("/private/db", response.text)
        with patch("services.training.evolution_view.rank_registered", side_effect=sqlite3.OperationalError("/private/db")):
            response = self.rank()
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("/private/db", response.text)

    def test_production_factory_uses_canonical_database(self):
        self.approve()
        config = self.path.parent / "profile.json"
        config.write_text(json.dumps({"studio_db": str(self.path), "cluster": asdict(self.profile),
                                      "ssh_alias": "test-ci"}))
        with patch.dict("os.environ", {"CAPIBARA_TRAINING_PROFILE": str(config),
                                       "CAPIBARA_TRAINING_TOKEN": self.token,
                                       "CAPIBARA_CODESPACES_CLIENT": "0", "CODESPACES": "false"}):
            # Real factory, real configured database. The view must not touch SSH.
            with patch("training.hpc.remote.ssh_client.SSHClient.run",
                       side_effect=AssertionError("unexpected remote operation")):
                with TestClient(app_factory()) as client:
                    result = client.get("/evolution/checkpoints", headers=self.headers)
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.json()["checkpoints"][0]["id"], self.node)
                    self.assertEqual(client.post("/evolution/rank", headers=self.headers,
                                                 json=self.payload).status_code, 200)


if __name__ == "__main__":
    unittest.main()

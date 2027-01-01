"""Private, offline Studio API and compatibility tests (no physical accelerator)."""
import copy
import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from statistics import median
from unittest.mock import Mock

from fastapi.testclient import TestClient
from scan_profiles.catalog import ScanProfileCatalog, runtime_identity, validate_target
from scan_profiles.policy import ScanProfileKey
from services.training.api import create_app
from services.training.connectivity import Connectivity
from services.training.experiment_service import ExperimentStore
from services.training.runtime_evidence import RuntimeEvidenceStore
from services.training.scan_profile_view import MAX_LOOKUP_BYTES, compare_attempt
from services.training.schemas import ExperimentRequest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.runtime_provenance import digest

URL = "/research/scan-profiles/recommend"


def target():
    versions = {"jax": "0.4.38", "jaxlib": "0.4.38", "libtpu": None}
    env = dict(platform="gpu", device_kind="NVIDIA H100", revision="a" * 40,
               runtime_id="fixture-driver", versions=versions, process_count=1, device_count=1)
    key = ScanProfileKey(env["platform"], env["device_kind"], runtime_identity(env["runtime_id"], versions),
                         1, 128, 128, 8, "bfloat16")
    return dict(schema_version=1, key=asdict(key), environment=env, coefficient_budget=8 * 1024**2,
                repetitions=3, requested_chunks=[16, 32, 64])


def report(t, seed):
    _, _, plans = validate_target(t)
    rows = []
    for plan, seconds in zip(plans, (1., .8, .7, .9)):
        samples = [seconds * .99, seconds, seconds * 1.01]
        stats = dict(argument_size_in_bytes=100, output_size_in_bytes=50,
                     temp_size_in_bytes=plan.coefficient_bytes + seed, alias_size_in_bytes=20,
                     estimated_data_bytes=130 + plan.coefficient_bytes + seed)
        rows.append(dict(candidate=f"xla_{plan.mode}_{plan.chunk_size}", plan=asdict(plan),
                         validated=True, seconds=samples, median_seconds=median(samples),
                         min_seconds=min(samples), max_seconds=max(samples), compiler_memory=stats))
    labels = [r["candidate"] for r in rows]
    return dict(profile_target=t, key=t["key"], seed=seed, coefficient_budget=t["coefficient_budget"],
                tolerance=2e-3, measurements=rows, native_evidence=None, peak_memory_bytes=None,
                round_order=[labels[i:] + labels[:i] for i in range(t["repetitions"])])


def observed_record(spec, devices=4):
    versions = dict.fromkeys(["jax", "jaxlib", "flax", "optax", "orbax-checkpoint", "numpy"], "0.4.38")
    runtime = dict(python="3.11.0", packages=versions, platform="gpu", process_count=1,
                   local_devices=devices, global_devices=devices, device_kinds=["NVIDIA H100"])
    return dict(schema_version="1.0", source={"sha": "a" * 40, "worktree_clean": True},
                dataset_sha256="b" * 64, dataset_digest_scope="selected_token_shards_v1",
                tokenizer_sha256=None, runtime=runtime, runtime_sha256=digest(runtime),
                specification={k: v for k, v in spec.items() if k not in ("dataset_id", "nodes", "minutes")}
                | {"platform": "gpu", "devices_per_node": devices}, model_config_sha256="c" * 64,
                provenance_status="runtime_observed_not_attested")


class TestScanProfileView(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "control.sqlite"
        self.store = ExperimentStore(self.db)
        self.evidence = RuntimeEvidenceStore(self.db)
        self.catalog = ScanProfileCatalog(self.db)
        self.connectivity = Connectivity(self.db)
        self.provider = Mock()
        self.provider.name = "marenostrum5"
        self.token = "x" * 40
        self.t = target()
        self.next_job = 42
        self.headers = {"Authorization": "Bearer " + self.token}
        self.client = TestClient(self.app(self.catalog))

    def app(self, catalog):
        profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
        return create_app(token=self.token, store=self.store, profile=profile, datasets={"corpus": "/tokens"},
                          provider_factory=lambda _: self.provider, runtime_evidence=self.evidence,
                          connectivity=self.connectivity, scan_profiles=catalog)

    def lookup(self, t=None, attempt=None):
        return self.client.post(URL, headers=self.headers,
                                json={"target_json": json.dumps(self.t if t is None else t), "attempt": attempt})

    def seed(self, missing_memory=False):
        for seed in range(3):
            r = report(self.t, seed)
            if missing_memory and seed == 2:
                r["measurements"][2]["compiler_memory"]["estimated_data_bytes"] = 1
            self.catalog.import_report(json.dumps(r).encode())

    def attempt(self, observe=False):
        spec = ExperimentRequest(dataset_id="corpus").model_dump()
        ident = self.store.create(spec)["id"]
        assert self.store.claim(ident)
        job = str(self.next_job)
        self.next_job += 1
        self.store.submitted(ident, job)
        if observe:
            record = observed_record(spec)
            text = json.dumps({"kind": "runtime_provenance", "record": record, "sha256": digest(record)})
            assert self.evidence.ingest(ident, 1, job, text)
        return {"experiment_id": ident, "number": 1}

    def test_auth_disabled_and_body_limits(self):
        body = {"target_json": json.dumps(self.t), "attempt": None}
        self.assertEqual(self.client.post(URL, json=body).status_code, 401)
        self.assertEqual(TestClient(self.app(None)).post(URL, headers=self.headers, json=body).status_code, 409)
        self.assertEqual(self.client.post(URL, headers=self.headers, content=b"x" * (MAX_LOOKUP_BYTES + 1)).status_code, 413)
        for invalid in ({**body, "path": "/etc"}, {**body, "attempt": {"experiment_id": "not-id", "number": 1}},
                        {**body, "attempt": {"experiment_id": "a" * 32, "number": True}},
                        {**body, "target_json": '{"key":1,"key":2}'},
                        {**body, "target_json": "x" * 16385},
                        {**body, "target_json": json.dumps({**self.t, "schema_version": 2})}):
            self.assertEqual(self.client.post(URL, headers=self.headers, json=invalid).status_code, 422)
        self.provider.submit.assert_not_called()

    def test_offline_exact_profile_and_memory(self):
        self.assertFalse(self.connectivity.enabled())
        empty = self.lookup().json()
        self.assertEqual(empty["recommendation"]["reason"], "insufficient_seeds")
        self.seed()
        result = self.lookup().json()
        self.assertEqual(result["compatibility"]["status"], "standalone")
        rec = result["recommendation"]
        self.assertEqual(rec["selected"]["mode"], "chunked")
        self.assertEqual(rec["selected"]["chunk_size"], 32)
        self.assertEqual(rec["seeds"], [0, 1, 2])
        self.assertEqual(len(rec["evidence_sha256"]), 3)
        row = rec["candidates"][2]
        base = 130 + row["plan"]["coefficient_bytes"]
        self.assertEqual(row["compiler_estimated_data_bytes"], {"min": base, "max": base + 2})
        self.assertEqual(row["compiler_memory_seed_count"], 3)
        for flag in ("runtime_verified", "runtime_modified", "submission_authorized"):
            self.assertIs(result[flag], False)
        self.assertIsNone(result["physical_peak_memory_bytes"])
        stale = copy.deepcopy(self.t)
        stale["environment"]["revision"] = "b" * 40
        self.assertEqual(self.lookup(stale).json()["recommendation"]["reason"], "insufficient_seeds")
        self.provider.submit.assert_not_called()
        self.provider.runtime_provenance.assert_not_called()
        self.assertFalse(self.connectivity.enabled())

    def test_missing_memory_does_not_invent_peak(self):
        self.seed(missing_memory=True)
        row = self.lookup().json()["recommendation"]["candidates"][2]
        self.assertEqual(row["compiler_memory_seed_count"], 2)
        self.assertIsNone(row["compiler_estimated_data_bytes"])

    def test_attempt_no_observation_and_actual_multigpu_block(self):
        self.seed()
        binding = self.attempt()
        result = self.lookup(attempt=binding).json()
        self.assertIsNone(result["recommendation"])
        self.assertEqual(result["compatibility"]["reasons"], ["no_runtime_observation"])
        actual = self.attempt(observe=True)
        result = self.lookup(attempt=actual).json()
        self.assertEqual(result["compatibility"]["reasons"], ["topology_mismatch"])
        self.assertEqual(len(result["compatibility"]["observation_sha256"]), 64)
        self.assertIsNone(result["recommendation"])
        self.assertEqual(self.store.get(actual["experiment_id"])["state"], "SUBMITTED")
        self.assertEqual(self.lookup(attempt={**actual, "number": 2}).json()["compatibility"]["reasons"],
                         ["no_confirmed_attempt"])
        self.assertEqual(self.lookup(attempt={"experiment_id": "b" * 32, "number": 1}).status_code, 404)
        self.provider.submit.assert_not_called()
        self.provider.runtime_provenance.assert_not_called()

    def test_v2_four_device_attempt_still_requires_exact_observation(self):
        from scan_profiles.distributed import SCHEME
        t = copy.deepcopy(self.t)
        t["schema_version"] = 2
        t["environment"]["device_count"] = 4
        t["topology"] = dict(scheme=SCHEME, execution_class="gpu_hardware", axis="data",
                             local_device_count=4, global_device_count=4, global_batch=4,
                             devices=[dict(id=i, process_index=0, device_kind="NVIDIA H100",
                                           coords=None, core_on_chip=None) for i in range(4)])
        standalone = self.lookup(t).json()
        self.assertEqual(standalone["recommendation"]["schema_version"], 2)
        self.assertEqual(standalone["recommendation"]["reason"], "insufficient_seeds")
        actual = self.attempt(observe=True)
        result = self.lookup(t, attempt=actual).json()
        self.assertEqual(result["compatibility"]["reasons"], ["exact_runtime_and_scan_shape_not_observed"])
        self.assertIsNone(result["recommendation"])
        self.provider.submit.assert_not_called()
        self.provider.runtime_provenance.assert_not_called()

    def test_partial_identity_never_promoted(self):
        binding = self.attempt()
        record = observed_record(ExperimentRequest(dataset_id="corpus").model_dump(), devices=1)
        evidence = Mock()
        evidence.list.return_value = [{"attempt": 1, "job_id": "42", "record": record, "sha256": digest(record)}]
        result = compare_attempt(self.t, binding, self.store, evidence)
        self.assertEqual(result["reasons"], ["exact_runtime_and_scan_shape_not_observed"])
        self.assertEqual(result["status"], "blocked")

    def test_corrupt_catalog_or_observation_fails_closed(self):
        self.seed()
        binding = self.attempt(observe=True)
        with sqlite3.connect(self.db) as db:
            db.execute("UPDATE scan_profile_reports_v1 SET sha256=? WHERE seed=0", ("f" * 64,))
            db.execute("UPDATE runtime_evidence SET sha256=?", ("f" * 64,))
        self.assertEqual(self.lookup().status_code, 503)
        self.assertEqual(self.lookup(attempt=binding).status_code, 503)
        self.provider.submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()

import copy
import hashlib
import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from unittest.mock import patch

from models.scan_dispatch import ScanProfileKey
from models.scan_profile_catalog import (
    MAX_REPORT_BYTES, MAX_SEEDS, ScanProfileCatalog, read_json, runtime_identity,
    validate_report, validate_target,
)


def target():
    versions = {"jax": "0.4.38", "jaxlib": "0.4.38", "libtpu": "0.0.55"}
    env = dict(platform="tpu", device_kind="TPU v5 lite", revision="a" * 40,
               runtime_id="driver-config", versions=versions, process_count=1, device_count=1)
    key = ScanProfileKey(env["platform"], env["device_kind"],
                         runtime_identity(env["runtime_id"], versions), 1, 16, 4, 8, "float32")
    return dict(schema_version=1, key=asdict(key), environment=env, coefficient_budget=4096,
                repetitions=3, requested_chunks=[4, 8])


def report(t, seed=0, ratios=(.8, .7)):
    _, _, plans = validate_target(t)
    rows = []
    for plan, seconds in zip(plans, (1., *ratios)):
        samples = [seconds * .99, seconds, seconds * 1.01]
        rows.append(dict(candidate=f"xla_{plan.mode}_{plan.chunk_size}", plan=asdict(plan),
                         validated=True, seconds=samples, median_seconds=median(samples),
                         min_seconds=min(samples), max_seconds=max(samples)))
    labels = [r["candidate"] for r in rows]
    return dict(profile_target=t, key=copy.deepcopy(t["key"]), seed=seed,
                coefficient_budget=t["coefficient_budget"], tolerance=2e-5,
                measurements=rows, native_evidence=None, peak_memory_bytes=None,
                round_order=[labels[i % len(labels):] + labels[:i % len(labels)]
                             for i in range(t["repetitions"])],
                selected={"mode": "pallas"})  # Advisory field is never consumed.


def raw(value):
    return json.dumps(value).encode()


class TestScanProfileCatalog(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "control.sqlite"
        # Coexist with the current artifact/experiment database.
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE artifacts (sha256 TEXT PRIMARY KEY)")
            db.execute("INSERT INTO artifacts VALUES ('untouched')")
        self.catalog = ScanProfileCatalog(self.path)
        self.target = target()

    def ingest(self, seed, ratios=(.8, .7)):
        return self.catalog.import_report(raw(report(self.target, seed, ratios)))

    def test_persistence_threshold_and_evidence_hashes(self):
        self.assertEqual(self.catalog.recommend(self.target)["reason"], "insufficient_seeds")
        for seed in range(2):
            self.assertTrue(self.ingest(seed))
        self.assertEqual(self.catalog.recommend(self.target)["selected"]["mode"], "sequential")
        self.assertTrue(self.ingest(2))
        result = ScanProfileCatalog(self.path).recommend(self.target)
        self.assertEqual(result["reason"], "consistent_improvement")
        self.assertEqual(result["selected"]["chunk_size"], 8)
        self.assertEqual(result["seeds"], [0, 1, 2])
        self.assertEqual(result["evidence_sha256"],
                         [hashlib.sha256(raw(report(self.target, s))).hexdigest() for s in range(3)])
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT * FROM artifacts").fetchall(), [("untouched",)])

    def test_worst_seed_disqualifies_fast_median(self):
        for seed in range(3):
            self.ingest(seed, ratios=(.85, .96 if seed == 2 else .2))
        result = self.catalog.recommend(self.target)
        self.assertEqual(result["selected"]["chunk_size"], 4)
        self.assertFalse(result["candidates"][2]["eligible"])
        self.ingest(3, ratios=(1.1, 1.1))
        self.assertEqual(self.catalog.recommend(self.target)["reason"], "no_consistent_improvement")

    def test_idempotence_and_conflict(self):
        self.assertTrue(self.ingest(1))
        self.assertFalse(self.ingest(1))
        with self.assertRaises(ValueError):
            self.ingest(1, (.7, .8))
        self.assertEqual(self.catalog.recommend(self.target)["seeds"], [1])

    def test_exact_target_invalidates_every_dimension(self):
        for seed in range(3):
            self.ingest(seed)
        variants = []
        for field, value in (("revision", "b" * 40), ("runtime_id", "new-driver"),
                             ("device_kind", "TPU v6"), ("platform", "gpu")):
            t = copy.deepcopy(self.target)
            t["environment"][field] = value
            if field in ("device_kind", "platform"):
                t["key"][field] = value
            t["key"]["runtime_id"] = runtime_identity(t["environment"]["runtime_id"],
                                                       t["environment"]["versions"])
            variants.append(t)
        for version in ("jax", "jaxlib", "libtpu"):
            t = copy.deepcopy(self.target)
            t["environment"]["versions"][version] = "changed"
            t["key"]["runtime_id"] = runtime_identity(t["environment"]["runtime_id"],
                                                       t["environment"]["versions"])
            variants.append(t)
        for field, value in (("batch", 2), ("length", 17), ("dim", 5),
                             ("state_size", 9), ("dtype", "bfloat16")):
            t = copy.deepcopy(self.target)
            t["key"][field] = value
            variants.append(t)
        for field, value in (("coefficient_budget", 2048), ("repetitions", 4),
                             ("requested_chunks", [4, 9])):
            t = copy.deepcopy(self.target)
            t[field] = value
            variants.append(t)
        for t in variants:
            with self.subTest(target=t):
                result = self.catalog.recommend(t)
                self.assertEqual(result["reason"], "insufficient_seeds")
                self.assertEqual(result["selected"]["mode"], "sequential")
                self.assertEqual(result["seeds"], [])

    def test_invalid_reports_are_atomic(self):
        original = report(self.target)
        variants = []
        for override in ({"seed": True}, {"seed": -1}, {"seed": 2**32},
                         {"native_evidence": {}}, {"peak_memory_bytes": 100},
                         {"coefficient_budget": 10}, {"round_order": []},
                         {"measurements": original["measurements"][:-1]},
                         {"measurements": original["measurements"] + original["measurements"][:1]},
                         {"tolerance": 1.0}):
            variants.append({**original, **override})
        for row_override in ({"validated": False}, {"validated": 1}, {"error": "failed"},
                             {"seconds": [1., 1.]}, {"seconds": [1., 1., float("nan")]},
                             {"seconds": [1., 1., True]}, {"seconds": [1., 1., -1.]},
                             {"median_seconds": .01}, {"min_seconds": .01},
                             {"plan": {"mode": "pallas", "chunk_size": 4,
                                       "coefficient_bytes": 1024}}):
            variant = copy.deepcopy(original)
            variant["measurements"][1].update(row_override)
            variants.append(variant)
        for variant in variants:
            with self.subTest(variant=variant):
                with self.assertRaises(ValueError):
                    self.catalog.import_report(raw(variant))
        self.assertEqual(self.catalog.recommend(self.target)["seeds"], [])

    def test_invalid_target_schema_and_bounds(self):
        for override in ({"schema_version": 2}, {"schema_version": True},
                         {"requested_chunks": [4, 4]}, {"requested_chunks": []},
                         {"repetitions": 2}, {"coefficient_budget": 1},
                         {"unexpected": True}):
            with self.assertRaises(ValueError):
                self.catalog.recommend({**self.target, **override})
        for field, value in (("process_count", 2), ("device_count", True),
                             ("revision", "main"), ("runtime_id", "")):
            t = copy.deepcopy(self.target)
            t["environment"][field] = value
            with self.assertRaises(ValueError):
                self.catalog.recommend(t)
        for payload in (b'{"x":1,"x":2}', b'{"x": NaN}', b'{"x": 1e999}',
                        b'\xff', b'x' * (MAX_REPORT_BYTES + 1)):
            with self.assertRaises(ValueError):
                self.catalog.import_report(payload)

    def test_digest_and_row_identity_checked_on_read(self):
        self.ingest(0)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE scan_profile_reports_v1 SET sha256=?", ("f" * 64,))
        with self.assertRaises(ValueError):
            self.catalog.recommend(self.target)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE scan_profile_reports_v1 SET seed=1, sha256=?",
                       (hashlib.sha256(raw(report(self.target))).hexdigest(),))
        with self.assertRaises(ValueError):
            self.catalog.recommend(self.target)

    def test_bounded_seeds(self):
        for seed in range(MAX_SEEDS):
            self.ingest(seed)
        with self.assertRaises(ValueError):
            self.ingest(MAX_SEEDS)
        self.assertFalse(self.ingest(0))

    def test_cli_import_and_recommend(self):
        from scripts.scan_profile_catalog import main
        source = Path(self.temp.name) / "report.json"
        source.write_bytes(raw(report(self.target)))
        target_path = Path(self.temp.name) / "target.json"
        target_path.write_bytes(raw(self.target))
        with patch("sys.argv", ["catalog", "--db", str(self.path), "import", str(source)]):
            with patch("builtins.print") as output:
                main()
            self.assertTrue(json.loads(output.call_args.args[0])["inserted"])
        with patch("sys.argv", ["catalog", "--db", str(self.path), "recommend", str(target_path)]):
            with patch("builtins.print") as output:
                main()
            self.assertEqual(json.loads(output.call_args.args[0])["reason"], "insufficient_seeds")


@unittest.skipUnless(find_spec("jax") is not None, "JAX required")
class TestActualBenchmarkEvidence(unittest.TestCase):
    def test_cpu_cli_report_import_and_target(self):
        import jax
        from scripts.benchmark_scan_dispatch import main
        if len(jax.local_devices()) != 1 or jax.process_count() != 1:
            self.skipTest("single-device pilot")
        if jax.default_backend() != "cpu":
            self.skipTest("CPU-only CI test")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = ["benchmark", "--runtime-id", "test-cpu", "--length", "9", "--dim", "4",
                    "--state-size", "8", "--chunks", "4", "8", "--repetitions", "3"]
            with patch("scripts.benchmark_scan_dispatch.clean_git_revision", return_value="a" * 40):
                target_path = root / "target.json"
                with patch("sys.argv", args + ["--describe-target", "--report", str(target_path)]):
                    main()
                t = read_json(target_path.read_bytes())
                catalog = ScanProfileCatalog(root / "catalog.sqlite")
                for seed in range(3):
                    report_path = root / f"seed-{seed}.json"
                    with patch("sys.argv", args + ["--seed", str(seed), "--report", str(report_path)]):
                        main()
                    observed, _, _ = validate_report(read_json(report_path.read_bytes()))
                    self.assertEqual(observed, t)
                    self.assertTrue(catalog.import_report(report_path.read_bytes()))
            result = catalog.recommend(t)
            self.assertEqual(result["seeds"], [0, 1, 2])
            self.assertIn(result["selected"]["mode"], ("sequential", "chunked"))
            # Timing statistics on shared CI runners are not a performance assertion.


if __name__ == "__main__":
    unittest.main()

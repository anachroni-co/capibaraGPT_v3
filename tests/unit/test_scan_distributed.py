"""Distributed protocol tests; actual JAX collectives on logical CPU devices in CI."""
import copy
import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from scan_profiles.catalog import ScanProfileCatalog, runtime_identity, validate_target, validate_report
from scan_profiles.distributed import SCHEME, paired_order
from scan_profiles.policy import ScanProfileKey


def target(count=4, platform="gpu"):
    kind = {"gpu": "NVIDIA H100", "cpu": "cpu", "tpu": "TPU v5 lite"}[platform]
    versions = {"jax": "0.4.38", "jaxlib": "0.4.38", "libtpu": None}
    env = dict(platform=platform, device_kind=kind, revision="a" * 40, runtime_id="fixture",
               versions=versions, process_count=1, device_count=count)
    key = ScanProfileKey(platform, kind, runtime_identity(env["runtime_id"], versions), 1, 16, 4, 8, "float32")
    topology = dict(scheme=SCHEME, execution_class={"gpu": "gpu_hardware", "cpu": "cpu_simulated",
                                                    "tpu": "tpu_hardware"}[platform], axis="data",
                    local_device_count=count, global_device_count=count, global_batch=count,
                    devices=[dict(id=i, process_index=0, device_kind=kind, coords=None, core_on_chip=None)
                             for i in range(count)])
    return dict(schema_version=2, key=asdict(key), environment=env, topology=topology,
                coefficient_budget=4096, requested_chunks=[4, 8], repetitions=3)


def pair(first, second, one, two, reps=3):
    return dict(validated=True, series={
        first: dict(seconds=[one] * reps, median_seconds=one),
        second: dict(seconds=[two] * reps, median_seconds=two)},
        round_order=paired_order(first, second, reps))


def report(t, seed=0):
    _, _, plans = validate_target(t)
    rows = []
    for plan, seconds in zip(plans, (1., .8, .7)):
        rows.append(dict(candidate=f"xla_{plan.mode}_{plan.chunk_size}", plan=asdict(plan),
                         validated=True, seconds=[seconds] * 3, median_seconds=seconds,
                         min_seconds=seconds, max_seconds=seconds))
    names = [r["candidate"] for r in rows]
    allocator = [dict(device_id=d["id"], stats=None) for d in t["topology"]["devices"]]
    result = dict(profile_target=t, key=t["key"], seed=seed, tolerance=2e-5,
                  coefficient_budget=t["coefficient_budget"], measurements=rows, native_evidence=None,
                  peak_memory_bytes=None, round_order=[names[i:] + names[:i] for i in range(3)])
    if t["schema_version"] == 2:
        result.update(collective=dict(logical_payload_bytes_per_device=128,
                                      pair=pair("pmean", "local_control", .1, .05)),
                      scaling=dict(global_batch=t["topology"]["global_batch"],
                                   reference_device_id=t["topology"]["devices"][0]["id"],
                                   pair=pair("single_device_vmap", "multi_device_pmap", 2., .8)),
                      allocator_before=allocator, allocator_after=copy.deepcopy(allocator))
    return result


class TestDistributedProtocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "control.sqlite"
        self.catalog = ScanProfileCatalog(self.db)
        self.t = target()

    def ingest(self, t, seed):
        return self.catalog.import_report(json.dumps(report(t, seed)).encode())

    def test_exact_topology_and_schema_isolation(self):
        for seed in range(3):
            self.assertTrue(self.ingest(self.t, seed))
        result = self.catalog.recommend(self.t)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["selected"]["chunk_size"], 8)
        self.assertEqual(result["distributed"]["median_paired_speedup"], 2.5)
        self.assertEqual(result["distributed"]["median_paired_efficiency"], .625)
        self.assertEqual(result["distributed"]["collective_median_seed_seconds"], .1)
        self.assertIsNone(result["distributed"]["physical_peak_memory_bytes"])
        self.assertFalse(self.ingest(self.t, 0))
        v1 = copy.deepcopy(self.t)
        del v1["topology"]
        v1["schema_version"] = 1
        v1["environment"]["device_count"] = 1
        self.assertEqual(self.catalog.recommend(v1)["reason"], "insufficient_seeds")
        for seed in range(3):
            r = report(self.t, seed)
            for field in ("collective", "scaling", "allocator_before", "allocator_after"):
                del r[field]
            r["profile_target"] = v1
            self.catalog.import_report(json.dumps(r).encode())
        self.assertNotIn("distributed", self.catalog.recommend(v1))
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM scan_profile_reports_v1").fetchone()[0], 3)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM scan_profile_reports_v2").fetchone()[0], 3)
        reorder = copy.deepcopy(self.t)
        reorder["topology"]["devices"].reverse()
        for other in (reorder, target(2), target(4, "cpu"), target(4, "tpu")):
            result = self.catalog.recommend(other)
            self.assertEqual(result["reason"], "insufficient_seeds")
            self.assertIsNone(result["distributed"])

    def test_reject_multi_host_heterogeneity_and_reference_budget(self):
        invalid = []
        for field, value in (("process_count", 2), ("device_count", 9), ("platform", [])):
            t = copy.deepcopy(self.t)
            t["environment"][field] = value
            invalid.append(t)
        for field, value in (("execution_class", "cpu_simulated"), ("global_batch", 5),
                             ("axis", "model"), ("global_device_count", 2)):
            t = copy.deepcopy(self.t)
            t["topology"][field] = value
            invalid.append(t)
        for field, value in (("id", 1), ("device_kind", "Other"), ("process_index", 1), ("coords", [True])):
            t = copy.deepcopy(self.t)
            t["topology"]["devices"][0][field] = value
            invalid.append(t)
        invalid.append({**self.t, "coefficient_budget": 512})
        for t in invalid:
            with self.subTest(target=t), self.assertRaises(ValueError):
                validate_target(t)

    def test_reject_invalid_communication_scaling_or_memory(self):
        r = report(self.t)
        variants = []
        for group, field, value in (
            ("collective", "logical_payload_bytes_per_device", 64),
            ("scaling", "reference_device_id", 9),
            ("scaling", "global_batch", 2),
        ):
            v = copy.deepcopy(r)
            v[group][field] = value
            variants.append(v)
        for group in ("collective", "scaling"):
            for field, value in (("validated", False), ("round_order", [])):
                v = copy.deepcopy(r)
                v[group]["pair"][field] = value
                variants.append(v)
            v = copy.deepcopy(r)
            row = next(iter(v[group]["pair"]["series"].values()))
            row["seconds"] = [1., 1., 0.]
            variants.append(v)
        v = copy.deepcopy(r)
        v["allocator_after"][0]["device_id"] = 3
        variants.append(v)
        v = copy.deepcopy(r)
        v["allocator_before"][0]["stats"] = {"peak_bytes_in_use": -1}
        variants.append(v)
        variants.append({**r, "peak_memory_bytes": 100})
        for v in variants:
            with self.subTest(value=v), self.assertRaises(ValueError):
                self.catalog.import_report(json.dumps(v).encode())
        self.assertEqual(self.catalog.recommend(self.t)["seeds"], [])

    def test_actual_collection_requires_all_seeds(self):
        for seed in range(2):
            self.ingest(self.t, seed)
        self.assertIsNone(self.catalog.recommend(self.t)["distributed"])
        self.ingest(self.t, 2)
        with sqlite3.connect(self.db) as db:
            db.execute("UPDATE scan_profile_reports_v2 SET sha256=? WHERE seed=1", ("f" * 64,))
        with self.assertRaises(ValueError):
            self.catalog.recommend(self.t)


@unittest.skipUnless(find_spec("jax") is not None, "JAX required")
class TestActualDistributedScan(unittest.TestCase):
    def test_logical_cpu_collective_and_profile(self):
        import jax
        from scripts.benchmark_scan_distributed import capture_target, benchmark
        count = jax.local_device_count()
        if jax.default_backend() != "cpu" or count not in (2, 4) or jax.process_count() != 1:
            self.skipTest("Run separately with two or four logical CPU devices")
        with tempfile.TemporaryDirectory() as temp, patch(
                "scripts.benchmark_scan_distributed.clean_git_revision", return_value="a" * 40):
            catalog = ScanProfileCatalog(Path(temp) / "control.sqlite")
            args = dict(platform="cpu", expected_devices=count, runtime_id="ci-logical-cpu",
                        batch=1, length=9, dim=4, state_size=8, coefficient_budget=4096,
                        chunks=[4, 8], repetitions=3)
            with self.assertRaises(ValueError):
                capture_target(**{**args, "expected_devices": count + 1}, dtype="float32")
            for dtype, seeds in (("float32", range(3)), ("bfloat16", range(1))):
                t = capture_target(**args, dtype=dtype)
                self.assertEqual(t["topology"]["execution_class"], "cpu_simulated")
                for seed in seeds:
                    r = benchmark(t, seed=seed)
                    self.assertTrue(r["collective"]["pair"]["validated"])
                    self.assertTrue(r["scaling"]["pair"]["validated"])
                    self.assertEqual(r["scaling"]["global_batch"], count)
                    self.assertEqual(r["collective"]["logical_payload_bytes_per_device"], 128)
                    self.assertIsNone(r["peak_memory_bytes"])
                    validate_report(r)
                    self.assertTrue(catalog.import_report(json.dumps(r).encode()))
                result = catalog.recommend(t)
                self.assertEqual(result["seeds"], list(seeds))
                if dtype == "float32":
                    self.assertEqual(result["distributed"]["execution_class"], "cpu_simulated")
                    self.assertGreater(result["distributed"]["median_paired_speedup"], 0)
                else:
                    self.assertIsNone(result["distributed"])


if __name__ == "__main__":
    unittest.main()

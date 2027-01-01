"""Offline gate tests; fixture counters never represent real hardware."""
import copy
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from scan_profiles.catalog import ScanProfileCatalog, canonical, runtime_identity
from scan_profiles.physical import (
    MEMORY_SCOPE, PROTOCOL, SLOTS, PhysicalCampaignCatalog, assemble, compare_scaling, consensus_sha,
    manifest_sha, match_target, validate_bundle, validate_manifest, validate_rank,
)
from scan_profiles.policy import ScanProfileKey


def raw(value):
    return canonical(value).encode()


def fixture(provider="mn5_h100", count=None, local=None, batch=1, campaign="c"*32):
    platform, kind, execution, default_count, default_local = {
        "mn5_h100": ("gpu", "NVIDIA H100 80GB HBM3", "gpu_hardware", 2, 4),
        "tpu_v5e": ("tpu", "TPU v5 lite", "tpu_hardware", 8, 8),
        "ci_cpu": ("cpu", "cpu", "cpu_simulated", 2, 1),
    }[provider]
    count = default_count if count is None else count
    local = default_local if local is None else local
    total = count * local
    m = dict(protocol=PROTOCOL, campaign=campaign, revision="a" * 40, provider=provider,
             runtime_id="fixture", allocation_label="test", process_count=count, local_devices=local,
             batch=batch, length=16, dim=4, state_size=8, dtype="float32", chunk=4,
             coefficient_budget=1024**2, repetitions=3, wall_minutes=2, max_device_minutes=1000)
    plans = validate_manifest(m)
    versions = dict(jax="0.4.38", jaxlib="0.4.38", libtpu="0.0.1" if platform == "tpu" else None)
    key = ScanProfileKey(platform, kind, runtime_identity(m["runtime_id"], versions), batch, 16, 4, 8, "float32")
    target = dict(protocol=PROTOCOL, key=asdict(key),
                  environment=dict(revision=m["revision"], runtime_id=m["runtime_id"], versions=versions,
                                   platform=platform, device_kind=kind, process_count=count, device_count=total),
                  topology=dict(scheme="pmap_shared_a_fp32", execution_class=execution, axis="data",
                                local_device_count=local, global_batch=total * batch,
                                devices=[dict(id=i, process_index=i // local, device_kind=kind,
                                              coords=[i // 8, i % 8] if platform == "tpu" else None,
                                              core_on_chip=0 if platform == "tpu" else None) for i in range(total)]),
                  coefficient_budget=m["coefficient_budget"], requested_chunks=[m["chunk"]], repetitions=3)
    reports = []
    for slot, (seed, candidate) in enumerate(SLOTS):
        for rank in range(count):
            offset = rank * local
            ids = list(range(offset, offset + local))
            runtime = dict(backend_version="fixture backend", python="3.11.0", numpy="2.1",
                           flags_sha256="b" * 64, driver_version="550.1" if platform == "gpu" else None,
                           libtpu_sha256="d" * 64 if platform == "tpu" else None,
                           host_sha256=f"{rank:064x}",
                           allocation_sha256=None if platform == "cpu" else "e" * 64)
            before = [dict(device_id=i, stats=dict(bytes_in_use=10, peak_bytes_in_use=20)) for i in ids]
            after = [dict(device_id=i, stats=dict(bytes_in_use=30,
                                                 peak_bytes_in_use=70 if candidate else 100)) for i in ids]
            reports.append(dict(manifest_sha256=manifest_sha(m), slot=slot, seed=seed,
                                candidate=asdict(plans[candidate]), rank=rank,
                                process_nonce=f"{slot * count + rank:032x}", target=copy.deepcopy(target),
                                runtime=runtime, consensus=dict(sha256=consensus_sha(m, target, slot),
                                                                axis_indices=ids, axis_sums=[total * (total + 1)//2]*local),
                                local_device_ids=ids, seconds=[.8, .8, .9] if candidate else [1., 1., 1.1],
                                elapsed_seconds=10., parity=dict(forward_state_numpy=True, six_gradients=True,
                                    shared_a_fp32=True, checked_samples=4, tolerance=2e-5),
                                allocator_before=before, allocator_after=after, memory_scope=MEMORY_SCOPE))
    return m, reports


class TestPhysicalCampaign(unittest.TestCase):
    def setUp(self):
        self.m, self.rows = fixture()

    def assemble(self):
        return assemble(self.m, [raw(r) for r in self.rows])

    def test_complete_reconstructed_manual_gate_and_catalog(self):
        report = self.assemble()
        self.assertEqual(report["status"], "eligible_for_manual_model_validation")
        self.assertEqual(report["blockers"], [])
        self.assertEqual([x["latency_ratio"] for x in report["paired_seeds"]], [.8] * 3)
        self.assertIsNone(report["recommendation"])
        self.assertIsNone(report["physical_peak_memory_bytes"])
        self.assertFalse(report["runtime_modified"])
        self.assertEqual(validate_bundle(raw(report)), report)
        self.assertEqual(assemble(self.m, [raw(r) for r in reversed(self.rows)]), report)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "control.sqlite"
            profiles = ScanProfileCatalog(path)
            catalog = PhysicalCampaignCatalog(path)
            self.assertTrue(catalog.import_bundle(raw(report)))
            self.assertFalse(catalog.import_bundle(raw(report)))
            self.assertEqual(catalog.get(self.m["campaign"]), report)
            with self.assertRaises(ValueError):
                profiles.import_report(raw(report))
            with self.assertRaises(ValueError):
                profiles.recommend(report["target"])
            self.rows[0]["seconds"][0] = 1.2
            with self.assertRaises(ValueError):
                catalog.import_bundle(raw(self.assemble()))
            with sqlite3.connect(path) as db:
                db.execute("UPDATE scan_physical_campaigns_v1 SET sha256=?", ("0"*64,))
            with self.assertRaises(ValueError):
                catalog.get(self.m["campaign"])

    def test_tpu64_capacity_and_bounds(self):
        m, rows = fixture("tpu_v5e")
        self.assertEqual(len(rows), 48)
        self.assertEqual(assemble(m, [raw(r) for r in rows])["status"], "eligible_for_manual_model_validation")
        for field, value in (("process_count", 9), ("local_devices", 4), ("max_device_minutes", 1),
                             ("length", 100000), ("chunk", 16), ("repetitions", 6),
                             ("wall_minutes", 0), ("provider", "unknown")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_manifest({**m, field: value})
        target = copy.deepcopy(rows[0]["target"])
        target["topology"]["devices"][1]["coords"] = target["topology"]["devices"][0]["coords"]
        with self.assertRaises(ValueError):
            match_target(m, target)

    def test_no_simulation_or_incomplete_counters_can_promote(self):
        m, rows = fixture("ci_cpu")
        result = assemble(m, [raw(r) for r in rows])
        self.assertEqual(result["status"], "blocked")
        self.assertIn("cpu_simulation_not_physical", result["blockers"])
        self.rows[0]["allocator_after"][0]["stats"] = None
        self.assertIn("isolated_allocator_peak_unavailable", self.assemble()["blockers"])
        self.rows[0]["allocator_after"][0]["stats"] = {"bytes_in_use": 10, "peak_bytes_in_use": 20}
        self.assertIn("isolated_allocator_peak_unavailable", self.assemble()["blockers"])
        self.rows[0]["allocator_after"][0]["stats"] = {"bytes_in_use": 10, "peak_bytes_in_use": 100}
        self.rows[2]["allocator_after"][0]["stats"]["peak_bytes_in_use"] = 101
        self.assertIn("allocator_high_water_regression", self.assemble()["blockers"])
        for r in self.rows:
            r["runtime"]["driver_version"] = None
        self.assertIn("incomplete_runtime_identity", self.assemble()["blockers"])

    def test_strict_worst_seed_and_slowest_rank(self):
        # Seed 1 candidate computed first, and one slow rank invalidates it.
        self.rows[4]["seconds"] = [1., 1., 1.]
        result = self.assemble()
        self.assertEqual(result["status"], "blocked")
        self.assertIn("paired_latency_improvement_below_5_percent", result["blockers"])
        self.assertEqual(result["paired_seeds"][1]["latency_ratio"], 1.)
        self.rows[4]["seconds"] = [.95, .95, .95]
        self.assertNotIn("paired_latency_improvement_below_5_percent", self.assemble()["blockers"])

    def test_duplicate_missing_mixed_rank_and_identity(self):
        for rows in (self.rows[:-1], [self.rows[0]]*len(self.rows)):
            with self.assertRaises(ValueError):
                assemble(self.m, [raw(r) for r in rows])
        for group, field, value in (
            (None, "process_nonce", self.rows[1]["process_nonce"]),
            ("runtime", "flags_sha256", "0"*64),
            ("target", "protocol", "wrong"),
            ("consensus", "axis_sums", [0]*4),
            ("parity", "six_gradients", False),
            (None, "elapsed_seconds", 121),
            (None, "seconds", [0., 1., 1.]),
            (None, "memory_scope", "physical_hbm"),
        ):
            rows = copy.deepcopy(self.rows)
            if group:
                rows[0][group][field] = value
            else:
                rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                assemble(self.m, [raw(r) for r in rows])
        for row in self.rows:
            row["runtime"]["host_sha256"] = "0"*64
        self.assertIn("distinct_host_identity_missing", self.assemble()["blockers"])

    def test_fixed_global_scaling_only(self):
        small_m, small_rows = fixture(count=1, batch=2, campaign="a"*32)
        small = assemble(small_m, [raw(r) for r in small_rows])
        large = self.assemble()
        result = compare_scaling(raw(small), raw(large))
        self.assertEqual(result["global_batch"], 8)
        self.assertEqual(result["baseline_median_speedup"], 1.)
        self.assertEqual(result["paired_seeds"][0]["candidate_efficiency"], .5)
        with self.assertRaises(ValueError):
            compare_scaling(raw(large), raw(small))
        incompatible_m, incompatible_rows = fixture(count=1, batch=1, campaign="b"*32)
        incompatible = assemble(incompatible_m, [raw(r) for r in incompatible_rows])
        with self.assertRaises(ValueError):
            compare_scaling(raw(incompatible), raw(large))

    def test_tampered_bundle_and_allocator(self):
        report = self.assemble()
        for field, value in (("recommendation", "chunked"), ("physical_peak_memory_bytes", 100),
                             ("status", "promoted"), ("runtime_modified", True)):
            with self.assertRaises(ValueError):
                validate_bundle(raw({**report, field: value}))
        report["evidence"][0]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            validate_bundle(raw(report))
        self.rows[0]["allocator_after"][0]["stats"]["peak_bytes_in_use"] = 1
        with self.assertRaises(ValueError):
            validate_rank(self.m, raw(self.rows[0]))


if __name__ == "__main__":
    unittest.main()

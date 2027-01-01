from dataclasses import replace
import unittest
from importlib.util import find_spec

from models.scan_dispatch import (
    ScanCapabilities,
    ScanMeasurement,
    ScanProfileKey,
    detect_capabilities,
    plan_scan,
    select_profiled_scan,
)


class TestScanProfiles(unittest.TestCase):
    def setUp(self):
        self.caps = ScanCapabilities("tpu", "synthetic", True)
        self.key = ScanProfileKey("tpu", "synthetic", "revision/compiler/driver",
                                  1, 16, 4, 8, "float32")
        self.budget = 4096
        shape = dict(batch=1, length=16, dim=4, state_size=8,
                     coefficient_budget=self.budget)
        self.baseline = plan_scan(self.caps, **shape, mode="sequential")
        self.chunked = plan_scan(self.caps, **shape, mode="chunked", chunk_size=8)
        self.ref = ScanMeasurement(self.key, self.baseline, 1., 5, True)
        self.fast = ScanMeasurement(self.key, self.chunked, .5, 5, True)

    def choose(self, measurements, key=None, budget=None):
        return select_profiled_scan(
            self.caps, self.key if key is None else key,
            coefficient_budget=self.budget if budget is None else budget,
            measurements=measurements,
        )

    def test_selects_verified_faster_plan(self):
        self.assertEqual(self.choose([self.fast, self.ref]), self.chunked)

    def test_requires_matching_reference(self):
        self.assertEqual(self.choose([self.fast]), self.baseline)
        self.assertEqual(self.choose([]), self.baseline)

    def test_invalid_profiles_fall_back(self):
        for candidate in (
            replace(self.fast, validated=False),
            replace(self.fast, median_seconds=float("nan")),
            replace(self.fast, median_seconds=float("inf")),
            replace(self.fast, median_seconds=0.),
            replace(self.fast, repetitions=2),
            replace(self.fast, median_seconds=.97),
            replace(self.fast, plan=replace(self.chunked, mode="pallas")),
            replace(self.fast, plan=replace(self.chunked, coefficient_bytes=1)),
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(self.choose([self.ref, candidate]), self.baseline)

    def test_version_shape_dtype_invalidation(self):
        for key in (replace(self.key, runtime_id="new driver"),
                    replace(self.key, length=15),
                    replace(self.key, dtype="bfloat16")):
            self.assertEqual(self.choose([self.ref, self.fast], key), self.baseline)

    def test_budget_change_invalidates_chunk(self):
        self.assertEqual(self.choose([self.ref, self.fast], budget=1024), self.baseline)

    def test_duplicate_profile_is_ambiguous(self):
        self.assertEqual(self.choose([self.ref, self.fast, self.fast]), self.baseline)
        self.assertEqual(self.choose([self.ref, self.ref, self.fast]), self.baseline)

    def test_wrong_device_or_missing_runtime_rejected(self):
        for key in (replace(self.key, platform="gpu"), replace(self.key, runtime_id="")):
            with self.assertRaises(ValueError):
                self.choose([], key)


@unittest.skipUnless(find_spec("jax") is not None, "JAX required")
class TestScanBenchmark(unittest.TestCase):
    def test_consumes_forward_and_gradients(self):
        import jax
        from scripts.benchmark_scan_dispatch import benchmark

        if len(jax.local_devices()) != 1 or jax.process_count() != 1:
            self.skipTest("single-device pilot")
        caps = detect_capabilities(jax.local_devices()[0])
        for dtype in ("float32", "bfloat16"):
            key = ScanProfileKey(caps.platform, caps.device_kind, "test",
                                 1, 9, 4, 8, dtype)
            report = benchmark(key, caps, coefficient_budget=4096,
                               chunks=(4, 8), repetitions=3)
            self.assertEqual(len(report["measurements"]), 3)
            for record in report["measurements"]:
                self.assertTrue(record["validated"], record)
                self.assertEqual(len(record["seconds"]), 3)
                self.assertGreater(record["median_seconds"], 0)
            self.assertIn(report["selected"]["mode"], ("sequential", "chunked"))
            self.assertIsNone(report["peak_memory_bytes"])
            self.assertIsNone(report["native_evidence"])
            self.assertEqual(len(report["round_order"]), 3)
            self.assertEqual(len({order[0] for order in report["round_order"]}), 3)
            for record in report["measurements"]:
                self.assertGreater(record["median_positions_per_second"], 0)
                self.assertIn("compiler_memory", record)


if __name__ == "__main__":
    unittest.main()

import copy
import unittest
from types import SimpleNamespace
from scripts.benchmark_scan_dispatch import (
    compiler_memory, device_memory, require_native_evidence, rotated_order, timing_summary,
)
from scripts.validate_pallas_native import EXPECTED_CASES
from scripts.validate_rd10 import DEVICE_KIND, MODES, REPETITIONS, SOURCE_SHA256

REVISION = "a" * 40


def native_fixture(platform, kind, versions):
    tests = [f"test[{i}-native_{platform}]" for i in range(EXPECTED_CASES)]
    return dict(accepted=True, revision=REVISION, exit_code=0, problems=[],
                target=platform, expected_device_kind=kind, runtime_id="config",
                devices=[dict(platform=platform, device_kind=kind)], versions=versions,
                selected=tests, passed=tests)


class TestScanBenchmarkProtocol(unittest.TestCase):
    def test_round_rotation(self):
        items = ["a", "b", "c"]
        self.assertEqual([rotated_order(items, n) for n in range(4)],
                         [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"], items])
        self.assertEqual(rotated_order([], 1), [])

    def test_timings_and_invalid_samples(self):
        self.assertEqual(timing_summary([2., 3., 1.], 16),
                         dict(median_seconds=2., min_seconds=1., max_seconds=3.,
                              median_positions_per_second=8.))
        for invalid in ([], [0.], [float("nan")], [float("inf")], [-1.]):
            self.assertIsNone(timing_summary(invalid, 16))

    def test_compiler_estimate_is_not_peak(self):
        stats = SimpleNamespace(argument_size_in_bytes=100, output_size_in_bytes=50,
                                temp_size_in_bytes=200, alias_size_in_bytes=20,
                                generated_code_size_in_bytes=70)
        compiled = SimpleNamespace(memory_analysis=lambda: stats)
        self.assertEqual(compiler_memory(compiled)["estimated_data_bytes"], 330)
        self.assertIsNone(compiler_memory(SimpleNamespace()))
        self.assertIsNone(compiler_memory(SimpleNamespace(memory_analysis=lambda: None)))
        stats.alias_size_in_bytes = 999
        self.assertIsNone(compiler_memory(compiled)["estimated_data_bytes"])

    def test_allocator_missing_or_global_only(self):
        device = SimpleNamespace(memory_stats=lambda: {"bytes_in_use": 10,
                                  "peak_bytes_in_use": 30, "unknown": 100})
        self.assertEqual(device_memory(device), {"bytes_in_use": 10, "peak_bytes_in_use": 30})
        self.assertIsNone(device_memory(SimpleNamespace()))
        self.assertIsNone(device_memory(SimpleNamespace(memory_stats=lambda: None)))

    def test_gpu_requires_exact_native_evidence(self):
        versions = dict(jax="x", jaxlib="x", libtpu=None)
        kind = "test H100"
        report = native_fixture("gpu", kind, versions)
        kwargs = dict(platform="gpu", kind=kind, versions=versions, runtime_id="config", revision=REVISION)
        require_native_evidence(report, **kwargs)
        for override in ({"accepted": False}, {"revision": "b" * 40},
                         {"runtime_id": "different"}, {"versions": {**versions, "jax": "y"}},
                         {"selected": report["selected"][:-1]},
                         {"problems": [{"outcome": "skipped"}]}):
            with self.assertRaises(ValueError):
                require_native_evidence({**report, **override}, **kwargs)
        with self.assertRaises(ValueError):
            require_native_evidence(report, **{**kwargs, "platform": "cpu"})

    def test_tpu_requires_both_evidence_types_and_real_outputs(self):
        versions = dict(jax="x", jaxlib="x", libtpu="y")
        native = native_fixture("tpu", DEVICE_KIND, versions)
        rows = []
        for mode in MODES:
            flags = "int32" if mode == "native_int32" else "bool"
            suffix = " | interpret" if mode == "interpret_bool" else ""
            output = (f"versions: {versions!r} | device: {DEVICE_KIND} | flags: {flags}{suffix}\n"
                      "grid step 0 (expect 0.0): [0.]\n"
                      "grid step 1 (expect 1.0): [1.]\nOK\n")
            for rep in range(1, REPETITIONS + 1):
                rows.append(dict(mode=mode, repetition=rep, outcome="pass",
                                 process=dict(exit_code=0, timed_out=False, stdout=output)))
        report = dict(accepted=True, revision=REVISION, runtime_id="config",
                      upstream_status="pass", source_sha256=SOURCE_SHA256,
                      preflight=dict(versions=versions, devices=native["devices"],
                                     backend="tpu", process_count=1),
                      reproductions=rows, capibara=native)
        kwargs = dict(platform="tpu", kind=DEVICE_KIND, versions=versions,
                      runtime_id="config", revision=REVISION)
        require_native_evidence(report, **kwargs)
        for invalid in (native, {**report, "reproductions": rows[:-1]},
                        {**report, "source_sha256": "bad"}):
            with self.assertRaises(ValueError):
                require_native_evidence(invalid, **kwargs)
        false_output = copy.deepcopy(report)
        false_output["reproductions"][0]["process"]["stdout"] = "OK"
        with self.assertRaises(ValueError):
            require_native_evidence(false_output, **kwargs)
        stale = copy.deepcopy(report)
        stale["capibara"]["revision"] = "b" * 40
        with self.assertRaises(ValueError):
            require_native_evidence(stale, **kwargs)


if __name__ == "__main__":
    unittest.main()

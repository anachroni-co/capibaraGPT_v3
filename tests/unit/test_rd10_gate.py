import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import validate_rd10 as rd


VERSIONS = {"jax": "0.12.1", "jaxlib": "0.12.1", "libtpu": "0.0.54"}
PREFLIGHT = {"backend": "tpu", "process_count": 1,
             "devices": [{"platform": "tpu", "device_kind": rd.DEVICE_KIND}],
             "versions": VERSIONS}


def process(stdout="", code=0, timed_out=False):
    return dict(exit_code=code, stdout=stdout, stderr="", timed_out=timed_out)


def repro_result(mode, wrong=False):
    flags = "int32" if mode == "native_int32" else "bool"
    interpreter = " | interpret" if mode == "interpret_bool" else ""
    return process(f"versions: {VERSIONS!r} | device: {rd.DEVICE_KIND} | flags: {flags}{interpreter}\n"
                   "grid step 0 (expect 0.0): [0.]\n"
                   f"grid step 1 (expect 1.0): [{'0.' if wrong else '1.'}]\n"
                   f"{'WRONG RESULT' if wrong else 'OK'}\n")


def native_report():
    selected = sorted(f"test_pallas_scan.py::test[{i}-native_tpu]" for i in range(rd.EXPECTED_CASES))
    return dict(accepted=True, exit_code=0, problems=[], target="tpu",
                expected_device_kind=rd.DEVICE_KIND, runtime_id="config",
                devices=PREFLIGHT["devices"], versions=VERSIONS,
                selected=selected, passed=selected)


class TestRD10Gate(unittest.TestCase):
    def test_digest_normalizes_transport_only(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "min.py"
            canonical = b"example\n"
            with patch.object(rd, "SOURCE_SHA256", hashlib.sha256(canonical).hexdigest()):
                for data in (b"example", b"example\r\n"):
                    path.write_bytes(data)
                    self.assertEqual(rd.source_bytes(path), canonical)
                path.write_bytes(b"edited\n")
                with self.assertRaises(ValueError):
                    rd.source_bytes(path)

    def test_version_parser_strict_three_key_mapping(self):
        self.assertEqual(rd.parse_versions(repr(VERSIONS)), VERSIONS)
        for value in ("{'jax': 'x', 'jax': 'y', 'jaxlib': 'x', 'libtpu': 'x'}",
                      "{'jax': 'x', 'jaxlib': 'x', 'libtpu': 'x', 'extra': 'x'}",
                      "{'jax': 'x', 'jaxlib': 'x', 'libtpu': None}",
                      "{'jax': fn(), 'jaxlib': 'x', 'libtpu': 'x'}"):
            with self.assertRaises(ValueError):
                rd.parse_versions(value)

    def test_exact_published_outputs(self):
        for mode in rd.MODES:
            self.assertEqual(rd.classify_repro(repro_result(mode), mode, VERSIONS), "pass")
        self.assertEqual(rd.classify_repro(repro_result("native_bool", True),
                                           "native_bool", VERSIONS), "reported_wrong_value")

    def test_wrong_identity_rejected(self):
        valid = repro_result("native_bool")
        for actual in (
            repro_result("interpret_bool"), repro_result("native_int32"),
            process(valid["stdout"].replace("0.0.54", "0.0.53.3")),
            process(valid["stdout"].replace(rd.DEVICE_KIND, "CPU")),
        ):
            self.assertEqual(rd.classify_repro(actual, "native_bool", VERSIONS), "error")

    def test_false_success_rejected(self):
        valid = repro_result("native_bool")["stdout"]
        for actual in (process("OK"), process(valid + "OK\n"),
                       process(valid.replace("[1.]", "[0.]")),
                       process(valid, 1), process(valid, timed_out=True),
                       process(valid.replace("grid step 0", "grid step 3"))):
            self.assertEqual(rd.classify_repro(actual, "native_bool", VERSIONS), "error")

    def test_preflight_hardware_version_and_count(self):
        self.assertEqual(rd.parse_preflight(process("RD10_PREFLIGHT=" + json.dumps(PREFLIGHT))),
                         PREFLIGHT)
        for override in ({"backend": "cpu"}, {"process_count": 2}, {"devices": []},
                         {"versions": {**VERSIONS, "libtpu": None}}):
            with self.assertRaises(ValueError):
                rd.parse_preflight(process("RD10_PREFLIGHT=" + json.dumps({**PREFLIGHT, **override})))

    def test_complete_repetitions_required(self):
        rows = [dict(mode=mode, repetition=i, outcome="pass")
                for mode in rd.MODES for i in range(1, rd.REPETITIONS + 1)]
        self.assertEqual(rd.upstream_status(rows), "pass")
        self.assertEqual(rd.upstream_status(rows[:-1]), "incomplete")
        self.assertEqual(rd.upstream_status(rows[:-1] + [rows[0]]), "incomplete")
        for row in rows:
            if row["mode"] == "native_bool":
                row["outcome"] = "reported_wrong_value"
        self.assertEqual(rd.upstream_status(rows), "reported_regression_observed")
        rows[-1]["outcome"] = "error"
        self.assertEqual(rd.upstream_status(rows), "fail")

    def test_native_report_must_match_same_runtime(self):
        good = native_report()
        self.assertTrue(rd.capibara_accepted(process(), good, PREFLIGHT, "config"))
        for override in ({"accepted": False}, {"runtime_id": "other"},
                         {"versions": {**VERSIONS, "libtpu": "0.0.50"}},
                         {"selected": good["selected"][:-1]},
                         {"problems": [{"outcome": "skipped"}]},
                         {"passed": good["passed"][:-1]},
                         {"selected": ["native_tpu"] * rd.EXPECTED_CASES,
                          "passed": ["native_tpu"] * rd.EXPECTED_CASES}):
            self.assertFalse(rd.capibara_accepted(process(), {**good, **override}, PREFLIGHT, "config"))

    def test_campaign_separates_success_and_reported_regression(self):
        for wrong in (False, True):
            with self.subTest(wrong=wrong), tempfile.TemporaryDirectory() as work:
                source = Path(work) / "repro.py"
                source.write_bytes(b"fixture\n")
                calls = []
                def fake_run(args, cwd, timeout):
                    calls.append(args)
                    if args[:2] == ["git", "rev-parse"]:
                        return process("a" * 40 + "\n")
                    if args[:2] == ["git", "status"]:
                        return process()
                    if args[1] == "-c":
                        return process("RD10_PREFLIGHT=" + json.dumps(PREFLIGHT))
                    if args[1] == "-m":
                        Path(args[-1]).write_text(json.dumps(native_report()))
                        return process("GO")
                    mode = "native_int32" if "--i32" in args else (
                        "interpret_bool" if "--interpret" in args else "native_bool")
                    return repro_result(mode, wrong and mode == "native_bool")
                with patch.object(rd, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()),                         patch.object(rd, "run_command", fake_run):
                    evidence = {"accepted": False}
                    rd.run_campaign(source, "config", 120, evidence)
                self.assertEqual(len(evidence["reproductions"]), 9)
                self.assertEqual(evidence["accepted"], not wrong)
                self.assertEqual(evidence["upstream_status"],
                                 "reported_regression_observed" if wrong else "pass")
                self.assertEqual(any(len(x) > 1 and x[1] == "-m" for x in calls), not wrong)


if __name__ == "__main__":
    unittest.main()

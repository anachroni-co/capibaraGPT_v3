import unittest
from types import SimpleNamespace
from scripts.validate_pallas_native import EXPECTED_CASES, NativeAudit


class TestNativeGate(unittest.TestCase):
    def make_audit(self, target="tpu"):
        audit = NativeAudit()
        ids = [f"test[{i}-native_{target}]" for i in range(EXPECTED_CASES)]
        audit.pytest_collection_finish(SimpleNamespace(
            items=[SimpleNamespace(nodeid=node) for node in ids]
        ))
        for node in ids:
            audit.pytest_runtest_logreport(SimpleNamespace(
                nodeid=node, when="call", passed=True, skipped=False,
                failed=False, outcome="passed"
            ))
        return audit

    def test_exact_native_matrix_accepts(self):
        self.assertTrue(self.make_audit().accepted(0, "tpu"))

    def test_missing_case_rejected(self):
        audit = self.make_audit()
        audit.selected.pop()
        self.assertFalse(audit.accepted(0, "tpu"))

    def test_skip_and_xfail_rejected(self):
        for skipped, xfail in [(True, False), (False, True)]:
            audit = self.make_audit()
            audit.pytest_runtest_logreport(SimpleNamespace(
                nodeid=next(iter(audit.selected)), when="call", passed=False,
                skipped=skipped, failed=False, outcome="skipped", wasxfail=xfail
            ))
            self.assertFalse(audit.accepted(0, "tpu"))

    def test_wrong_device_or_nonzero_exit_rejected(self):
        self.assertFalse(self.make_audit("gpu").accepted(0, "tpu"))
        self.assertFalse(self.make_audit().accepted(1, "tpu"))

    def test_empty_collection_rejected(self):
        self.assertFalse(NativeAudit().accepted(0, "tpu"))


if __name__ == "__main__":
    unittest.main()

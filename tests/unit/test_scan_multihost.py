"""Standard-library tests of diagnostic evidence and adversarial rank mixing."""
import copy
import sqlite3
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from scan_profiles.catalog import ScanProfileCatalog, canonical, runtime_identity
from scan_profiles.multihost import (
    PROTOCOL, MultiHostEvidenceCatalog, assemble, campaign_identity, labels_and_orders,
    validate_aggregate, validate_rank, validate_target,
)
from scan_profiles.policy import ScanProfileKey


def fixture():
    versions = dict(jax="0.4.38", jaxlib="0.4.38", libtpu=None)
    key = ScanProfileKey("cpu", "cpu", runtime_identity("fixture", versions), 1, 16, 4, 8, "float32")
    target = dict(protocol=PROTOCOL, key=asdict(key),
                  environment=dict(revision="a" * 40, runtime_id="fixture", versions=versions,
                                   platform="cpu", device_kind="cpu", process_count=2, device_count=2),
                  topology=dict(scheme="pmap_shared_a_fp32", execution_class="cpu_simulated", axis="data",
                                local_device_count=1, global_batch=2,
                                devices=[dict(id=i, process_index=i, device_kind="cpu", coords=None,
                                              core_on_chip=None) for i in range(2)]),
                  coefficient_budget=8192, requested_chunks=[4, 8], repetitions=3)
    _, plans = validate_target(target)
    labels, orders = labels_and_orders(plans, 3)
    campaign, seed = "a" * 32, 0
    return [dict(target=copy.deepcopy(target), campaign=campaign, seed=seed, rank=i,
                 local_device_ids=[i], round_order=copy.deepcopy(orders),
                 consensus=dict(sha256=campaign_identity(target, campaign, seed),
                                axis_indices=[i], axis_sums=[3]),
                 measurements=[dict(candidate=label, plan=asdict(plan), forward_oracle=True,
                                    six_gradients=True, shared_a_reduced=True,
                                    seconds=[1., 5., 1.] if i == 0 else [5., 1., 1.])
                               for plan, label in zip(plans, labels)]) for i in range(2)]


def raw(value):
    return canonical(value).encode()


class TestMultiHostEvidence(unittest.TestCase):
    def setUp(self):
        self.ranks = fixture()

    def assemble(self):
        return assemble([raw(r) for r in self.ranks])

    def test_complete_order_independent_and_slowest_rank_per_round(self):
        report = self.assemble()
        self.assertEqual(report, assemble(list(reversed([raw(r) for r in self.ranks]))))
        self.assertEqual(report["measurements"][0]["max_rank_seconds"], [5., 5., 1.])
        self.assertEqual(report["measurements"][0]["median_max_rank_seconds"], 5.)
        self.assertIsNone(report["recommendation"])
        self.assertIsNone(report["physical_peak_memory_bytes"])
        self.assertEqual(validate_aggregate(raw(report)), report)

    def test_reject_incomplete_duplicate_and_mixed_campaigns(self):
        a, b = self.ranks
        for files in ([a], [a, a], [a, b, b]):
            with self.subTest(files=len(files)), self.assertRaises(ValueError):
                assemble([raw(r) for r in files])
        for field, value in (("seed", 3), ("campaign", "b" * 32)):
            other = copy.deepcopy(b)
            other[field] = value
            other["consensus"]["sha256"] = campaign_identity(other["target"], other["campaign"], other["seed"])
            validate_rank(raw(other))  # Valid individually, not a valid shared campaign.
            with self.assertRaises(ValueError):
                assemble([raw(a), raw(other)])
        other = copy.deepcopy(b)
        other["target"]["environment"]["revision"] = "b" * 40
        other["consensus"]["sha256"] = campaign_identity(other["target"], other["campaign"], other["seed"])
        with self.assertRaises(ValueError):
            assemble([raw(a), raw(other)])

    def test_fail_closed_rank_evidence(self):
        r = self.ranks[0]
        for field, value in (("local_device_ids", [1]), ("rank", True), ("round_order", [])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_rank(raw({**r, field: value}))
        for field, value in (("sha256", "0" * 64), ("axis_indices", [1]), ("axis_sums", [2])):
            other = copy.deepcopy(r)
            other["consensus"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_rank(raw(other))
        for field, value in (("six_gradients", False), ("forward_oracle", False),
                             ("shared_a_reduced", False), ("seconds", [0., 1., 1.]),
                             ("seconds", [True, 1., 1.]), ("seconds", [1., 1.])):
            other = copy.deepcopy(r)
            other["measurements"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_rank(raw(other))
        with self.assertRaises(ValueError):
            validate_rank(b' ' * (49 * 1024))

    def test_topology_validation_and_budget(self):
        t = self.ranks[0]["target"]
        for group, field, value in (
            ("environment", "process_count", 1), ("environment", "device_count", 3),
            ("topology", "local_device_count", True), ("topology", "global_batch", 1),
            ("topology", "execution_class", "gpu_hardware"),
        ):
            other = copy.deepcopy(t)
            other[group][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_target(other)
        for field, value in (("id", 1), ("process_index", 1), ("device_kind", "other"), ("coords", [True])):
            other = copy.deepcopy(t)
            other["topology"]["devices"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_target(other)
        with self.assertRaises(ValueError):
            validate_target({**t, "coefficient_budget": 512})

    def test_tampering_and_catalog_no_promotion(self):
        report = self.assemble()
        for field, value in (("recommendation", "chunked"), ("physical_peak_memory_bytes", 1)):
            with self.assertRaises(ValueError):
                validate_aggregate(raw({**report, field: value}))
        for field, value in (("sha256", "0" * 64), ("raw", "{}")):
            other = copy.deepcopy(report)
            other["evidence"][0][field] = value
            with self.assertRaises(ValueError):
                validate_aggregate(raw(other))
        other = copy.deepcopy(report)
        other["measurements"][0]["median_max_rank_seconds"] = 1.
        with self.assertRaises(ValueError):
            validate_aggregate(raw(other))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "control.sqlite"
            profiles = ScanProfileCatalog(path)
            catalog = MultiHostEvidenceCatalog(path)
            self.assertTrue(catalog.import_report(raw(report)))
            self.assertFalse(catalog.import_report(raw(report)))
            self.assertEqual(catalog.get(report["campaign"]), report)
            self.assertIsNone(catalog.get("b" * 32))
            with self.assertRaises(ValueError):
                profiles.import_report(raw(report))
            with self.assertRaises(ValueError):
                profiles.recommend(report["target"])
            self.ranks[1]["measurements"][0]["seconds"][0] = 4.
            with self.assertRaises(ValueError):
                catalog.import_report(raw(self.assemble()))
            with sqlite3.connect(path) as db:
                db.execute("UPDATE scan_multihost_evidence_v1 SET sha256=?", ("0" * 64,))
            with self.assertRaises(ValueError):
                catalog.get(report["campaign"])


if __name__ == "__main__":
    unittest.main()

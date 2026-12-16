import copy
import unittest

from services.training import evolution as e


def fixture():
    records, snapshots = [], {}
    for step, purpose in [(1, "general"), (2, "math"), (3, "code"), (4, "science")]:
        runtime = {"schema_version": "1.1", "dataset_manifest_sha256": "d"*64,
                   "tokenizer_sha256": "b"*64, "model_config_sha256": "a"*64,
                   "source": {"sha": "c"*40}}
        snap = {"experiment_id": "e"*32, "schema_version": "2.0",
                "specification": {"dataset_id": "d"*64},
                "observations": [{"attempt": 1, "runtime": runtime,
                                  "checkpoints": [{"step": step, "metadata_present": True}]}]}
        snapshots[e.digest(snap)] = snap
        record = {"version": 1, "snapshot": e.digest(snap), "experiment": "e"*32,
                  "attempt": 1, "step": step, "artifact": str(step)*64,
                  "architecture": "transformer-mamba", "parameters": 300_000_000,
                  "config": "a"*64, "tokenizer": "b"*64, "tensors": "f"*64,
                  "dataset": "d"*64, "source": "c"*40, "kind": "weights",
                  "purposes": [purpose], "parents": [e.checkpoint(records[0])] if records else [],
                  "operation": "train"}
        records.append(record)
    spec = {"version": 1, "benchmark": "1"*64, "evaluator": "2"*64, "hardware": "3"*64,
            "objectives": {"math": {"minimum": 50, "weight": 1},
                           "code": {"minimum": 50, "weight": 1}}}
    evidence = {}
    for record, scores in zip(records, [(60,60), (95,70), (75,98), (55,55)]):
        ident = e.checkpoint(record)
        job = e.request(ident, record, spec, "marenostrum5", 10, 4)
        report = {"version": 1, "request": e.digest(job), "checkpoint": ident,
                  "artifact": record["artifact"], "protocol": e.protocol(spec),
                  "target": "marenostrum5", "job_id": str(record["step"]),
                  "integrity_ok": True, "finite_ok": True, "regression_ok": True,
                  "scores": dict(zip(("math","code"), scores))}
        evidence[ident] = {"request": job, "report": report}
    return records, spec, evidence, snapshots


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.records, self.spec, self.evidence, self.snapshots = fixture()
        self.ids = [e.checkpoint(n) for n in self.records]

    def rank(self):
        return e.selection(self.records, self.spec, self.evidence,
                           {e.digest(v["report"]) for v in self.evidence.values()}, self.snapshots)

    def test_champions_and_pareto(self):
        cohort, = self.rank()["cohorts"]
        self.assertEqual(cohort["champions"], {"math": self.ids[1], "code": self.ids[2]})
        self.assertEqual(set(cohort["pareto"]), set(self.ids[1:3]))
        self.assertEqual(len(cohort["candidates"]), 1)
        self.assertEqual(set(cohort["candidates"][0]["parents"]), set(self.ids[1:3]))
        self.assertEqual(cohort["profiles"][self.ids[1]]["cqs"], 82.5)

    def test_duplicate_and_missing_parent(self):
        with self.assertRaises(ValueError):
            e.lineage(self.records + [self.records[0]])
        with self.assertRaises(ValueError):
            e.lineage(self.records[1:])

    def test_invalid_assumptions(self):
        for key, value in [("step", True), ("artifact", "x"*64), ("purposes", ["unknown"]),
                           ("parents", [self.ids[0], self.ids[0]]), ("kind", "pickle")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.checkpoint(dict(self.records[1], **{key: value}))

    def test_snapshot_binding(self):
        node = self.records[1]
        self.assertEqual(e.from_snapshot(node, self.snapshots[node["snapshot"]]), self.ids[1])
        for key, value in [("step", 999), ("attempt", 2), ("config", "9"*64),
                           ("source", "0"*40), ("tokenizer", "9"*64)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.from_snapshot(dict(node, **{key: value}), self.snapshots[node["snapshot"]])
        self.snapshots.pop(node["snapshot"])
        with self.assertRaises(ValueError):
            self.rank()

    def test_resume_requires_full_state_and_forward_step(self):
        child = dict(self.records[1], operation="resume", kind="full_state")
        with self.assertRaises(ValueError):
            e.lineage([self.records[0], child])
        parent = dict(self.records[0], kind="full_state")
        child = dict(child, parents=[e.checkpoint(parent)], step=1, attempt=2)
        # Distinct observation identity: rejection must come from the resume
        # step rule, not from duplicate (experiment, attempt, step, kind).
        with self.assertRaisesRegex(ValueError, "Invalid resume ancestry"):
            e.lineage([parent, child])
        child["step"] = 2
        e.lineage([parent, child])

    def test_gates_and_minimum(self):
        for key in ("integrity_ok", "finite_ok", "regression_ok"):
            with self.subTest(key=key):
                self.evidence[self.ids[1]]["report"][key] = False
                cohort, = self.rank()["cohorts"]
                self.assertNotIn(self.ids[1], cohort["profiles"])
                self.evidence[self.ids[1]]["report"][key] = True
        self.evidence[self.ids[1]]["report"]["scores"]["code"] = 49
        cohort, = self.rank()["cohorts"]
        self.assertNotIn(self.ids[1], cohort["profiles"])

    def test_untrusted_or_mismatched_report(self):
        with self.assertRaises(ValueError):
            e.selection(self.records, self.spec, self.evidence, set(), self.snapshots)
        self.evidence[self.ids[1]]["report"]["artifact"] = "0"*64
        with self.assertRaises(ValueError):
            self.rank()

    def test_nonfinite_or_incomplete_scores(self):
        for bad in (float("nan"), float("inf"), True, -1, 101):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.evidence[self.ids[1]]["report"]["scores"]["math"] = bad
                self.rank()
        self.evidence[self.ids[1]]["report"]["scores"] = {"math": 80}
        with self.assertRaises(ValueError):
            self.rank()

    def test_request_constraints(self):
        for target, minutes, devices in [("local_cpu", 10, 4), ("google_tpu", 0, 4),
                                         ("marenostrum5", 10, True)]:
            with self.assertRaises(ValueError):
                e.request(self.ids[0], self.records[0], self.spec, target, minutes, devices)
        job = e.request(self.ids[0], self.records[0], self.spec, "google_tpu", 10, 8)
        self.assertEqual(job["accelerator_minutes"], 80)
        job["accelerator_minutes"] = 1
        with self.assertRaises(ValueError):
            e.validate_request(job, self.ids[0], self.records[0], self.spec)

    def test_compatibility_and_ties(self):
        a,b = self.records[1:3]
        roots = frozenset({self.ids[0]})
        self.assertTrue(e.compatible(a, b, roots, roots))
        self.assertFalse(e.compatible(a, b, roots, frozenset({self.ids[3]})))
        self.assertFalse(e.compatible(a, dict(b, tensors="0"*64), roots, roots))
        self.assertFalse(e.compatible(a, dict(b, kind="adapter"), roots, roots))
        self.assertFalse(e.dominates({"math": 50}, {"math": 50}))
        self.assertFalse(e.dominates({"math": 60, "code": 40}, {"math": 50, "code": 50}))

    def test_missing_evaluation_not_champion(self):
        self.evidence.pop(self.ids[1])
        self.assertIn(self.ids[1], self.rank()["unevaluated"])

    def test_artifact_alias_rejected(self):
        alias = dict(self.records[1], artifact=self.records[0]["artifact"])
        with self.assertRaisesRegex(ValueError, "Duplicate artifact"):
            e.lineage([self.records[0], alias])

    def test_conflicting_observation_rejected(self):
        alias = dict(self.records[1], artifact="9"*64, purposes=["science"])
        with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
            e.lineage(self.records + [alias])

    def test_rejection_audit(self):
        report = self.evidence[self.ids[1]]["report"]
        report["integrity_ok"] = False
        report["scores"]["code"] = 49
        result = self.rank()
        self.assertEqual(result["rejected"][self.ids[1]],
                         {"reasons": ["integrity_ok", "minimum:code"], "report": e.digest(report)})
        self.assertNotIn(self.ids[1], result["unevaluated"])
        self.assertNotIn(self.ids[1], result["cohorts"][0]["profiles"])

    def test_protocol_and_target_isolation(self):
        entry = self.evidence[self.ids[1]]
        entry["request"] = e.request(self.ids[1], self.records[1], self.spec, "google_tpu", 10, 4)
        entry["report"].update(request=e.digest(entry["request"]), target="google_tpu")
        self.assertEqual(len(self.rank()["cohorts"]), 2)
        self.spec["benchmark"] = "9"*64
        with self.assertRaises(ValueError):
            self.rank()


if __name__ == "__main__":
    unittest.main()

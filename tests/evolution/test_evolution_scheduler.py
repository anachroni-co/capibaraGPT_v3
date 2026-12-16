import sqlite3
import unittest
from contextlib import closing

from services.training import evolution as e
from services.training import evolution_scheduler as scheduler
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_store import EvolutionStore
import test_evolution_integrity as integrity_fixture


class Transport:
    def __init__(self, output):
        self.output = output
        self.commands = []

    def run(self, args):
        self.commands.append(args)
        return self.output


# Reuse the real-byte fixture, not the test methods of IntegrityTests.
class SchedulerTests(unittest.TestCase):
    def setUp(self):
        integrity_fixture.IntegrityTests.setUp(self)
        self.write = integrity_fixture.IntegrityTests.write.__get__(self)
        artifact = self.write()
        self.db = self.root / "studio.db"
        ArtifactCatalog(self.db).register(artifact["sha256"], artifact["size_bytes"], "local", artifact["locator"])
        self.store = EvolutionStore(self.db)
        self.ident = e.checkpoint(self.node)
        self.store.register([self.node], self.snapshots)
        self.job = e.request(self.ident, self.node, self.spec, "marenostrum5", 10, 4)
        self.report = {"version": 1, "request": e.digest(self.job), "checkpoint": self.ident,
                       "artifact": self.node["artifact"], "protocol": e.protocol(self.spec),
                       "target": "marenostrum5", "job_id": "123", "integrity_ok": True,
                       "finite_ok": True, "regression_ok": True, "scores": {"math": 80, "code": 80}}
        self.receipt = self.store.approve(self.spec, self.job, self.report, e.digest(self.report))
        self.output = "123|" + scheduler.job_name(e.digest(self.job)) + "|COMPLETED|0:0"

    def bind(self):
        return self.store.bind_evaluation_job(self.spec, self.job, "123", "a"*64)

    def test_accounting_identity_and_read_only(self):
        transport = Transport(self.output)
        proof = scheduler.completed_slurm(transport, "123", e.digest(self.job))
        self.assertEqual(proof["job_id"], "123")
        self.assertEqual(transport.commands[0][:4], ["sacct", "-X", "-j", "123"])

    def test_missing_ambiguous_mismatch_and_failed(self):
        for output, reason in (
            ("", "Missing or ambiguous"),
            (self.output + "\n" + self.output, "Missing or ambiguous"),
            (self.output.replace("123|", "456|"), "Scheduler job identity"),
            (self.output.replace("capibara-eval-", "training-"), "Scheduler request identity"),
            (self.output.replace("COMPLETED", "FAILED"), "not successfully"),
            (self.output.replace("0:0", "1:0"), "not successfully"),
        ):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, reason):
                scheduler.completed_slurm(Transport(output), "123", e.digest(self.job))

    def test_reject_tpu_and_untrusted_dispatch(self):
        tpu = e.request(self.ident, self.node, self.spec, "google_tpu", 10, 8)
        with self.assertRaisesRegex(ValueError, "scheduler unsupported"):
            self.store.bind_evaluation_job(self.spec, tpu, "123", "a"*64)
        with self.assertRaisesRegex(ValueError, "Invalid content identity"):
            self.store.bind_evaluation_job(self.spec, self.job, "123", "unreviewed")

    def test_binding_conflict_and_request_replay(self):
        self.assertEqual(self.bind(), self.bind())
        changed = e.request(self.ident, self.node, self.spec, "marenostrum5", 20, 4)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.store.bind_evaluation_job(self.spec, changed, "123", "a"*64)
        report = dict(self.report, request=e.digest(changed))
        receipt = self.store.approve(self.spec, changed, report, e.digest(report))
        with self.assertRaisesRegex(ValueError, "dispatch binding mismatch"):
            self.store.attest_slurm(receipt, Transport(self.output))

    def test_attestation_required_for_strict_ranking(self):
        self.bind()
        plain = self.store.rank(self.spec, [self.receipt], self.snapshots, verify_files=True)
        self.assertEqual(len(plain["projection"]["cohorts"]), 1)
        blocked = self.store.rank(self.spec, [self.receipt], self.snapshots, verify_files=True, require_scheduler=True)
        self.assertEqual(blocked["projection"]["cohorts"], [])
        self.assertIn(self.ident, blocked["scheduler_blocked"])
        proof = self.store.attest_slurm(self.receipt, Transport(self.output))
        self.assertEqual(proof, self.store.attest_slurm(self.receipt, Transport(self.output)))
        good = self.store.rank(self.spec, [self.receipt], self.snapshots, verify_files=True, require_scheduler=True)
        self.assertEqual(good["scheduler_verified"][self.ident], proof)
        self.assertEqual(len(good["projection"]["cohorts"]), 1)
        self.assertEqual(self.store.history(good["id"]), good)
        self.file.write_bytes(b"corrupt")
        bad = self.store.rank(self.spec, [self.receipt], self.snapshots, verify_files=True, require_scheduler=True)
        self.assertEqual(bad["projection"]["cohorts"], [])

    def test_reject_unregistered_and_second_report(self):
        with self.assertRaisesRegex(ValueError, "not registered"):
            self.store.attest_slurm(self.receipt, Transport(self.output))
        self.bind()
        self.store.attest_slurm(self.receipt, Transport(self.output))
        report = dict(self.report, scores={"math": 99, "code": 99})
        other = self.store.approve(self.spec, self.job, report, e.digest(report))
        with self.assertRaisesRegex(ValueError, "already attested"):
            self.store.attest_slurm(other, Transport(self.output))

    def test_corrupt_observation_blocks(self):
        self.bind()
        self.store.attest_slurm(self.receipt, Transport(self.output))
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE evolution_scheduler_evidence SET payload='{}' WHERE receipt=?", (self.receipt,))
        result = self.store.rank(self.spec, [self.receipt], self.snapshots, verify_files=True, require_scheduler=True)
        self.assertEqual(result["projection"]["cohorts"], [])
        self.assertEqual(result["scheduler_blocked"][self.ident], "Corrupt scheduler observation")

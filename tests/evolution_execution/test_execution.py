import json
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution_dispatch"))
import test_dispatch
from services.training import evolution as e
from services.training.budget_view import BudgetView
from services.training.evolution_execution import ExecutionJournal
from services.training.evolution_journal import EvidenceJournal


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.f = test_dispatch.DispatchTests("test_preview_and_confirm")
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.transport = Mock()
        self.executor = ExecutionJournal(self.f.path, self.transport)
        self.evidence = EvidenceJournal(self.f.path)

    def row(self, job="700", request=None, state="COMPLETED", code="0:0", elapsed="61", tres="cpu=80,gres/gpu=4"):
        request = request or self.f.req
        return f"{job}|capibara-eval-{request}|{state}|{code}|{elapsed}|{tres}"

    def observe(self, raw=None, job="700", request=None):
        self.transport.run.return_value = raw if raw is not None else self.row()
        return self.executor.reconcile(request or self.f.req, job, actor="operator", reason="review sacct")

    def decide(self, ident):
        return self.evidence.decide(ident, "approve", actor="reviewer", reason="review benchmarks")

    def test_completion_and_accounting(self):
        self.f.send()
        ident, _ = self.evidence.receive(self.f.bundle())
        self.assertEqual(self.evidence.approved(), {})
        with self.assertRaisesRegex(ValueError, "Verified successful"):
            self.decide(ident)
        result = self.observe()
        self.transport.run.assert_called_once_with(["sacct", "-X", "-j", "700", "--noheader",
            "--parsable2", "--format=JobIDRaw,JobName%100,State%40,ExitCode,ElapsedRaw,AllocTRES"])
        self.assertTrue(result["eligible"])
        self.assertEqual(result["allocated_gpu_seconds"], 244)
        self.assertEqual(self.executor.status(self.f.req), result)
        self.assertEqual(self.evidence.approved(), {})
        self.decide(ident)
        self.assertIn(ident, self.evidence.approved())
        view = BudgetView(self.f.training, self.f.mn5).snapshot()
        self.assertEqual(view["evaluation_observed_jobs"], 1)
        self.assertEqual(view["evaluation_observed_gpu_seconds"], 244)
        self.assertEqual(view["evaluation_reserved_gpu_minutes"], 40)
        self.assertEqual(view["remaining_gpu_minutes"], 60)
        self.assertIsNone(view["actual_consumed_gpu_minutes"])

    def test_no_claim_and_wrong_receipt(self):
        with self.assertRaisesRegex(ValueError, "Managed MN5"):
            self.observe()
        self.f.send()
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            self.observe(job="701")
        self.transport.run.assert_not_called()

    def test_wrong_job_or_request(self):
        self.f.send()
        for row in (self.row(job="701"), self.row(request="1"*64)):
            from services.training.evolution_scheduler import terminal_slurm
            self.transport.run.return_value = row
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "identity mismatch"):
                terminal_slurm(self.transport, "700", self.f.req)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.observe(row)
        self.assertIsNone(self.executor.status(self.f.req))

    def test_empty_ambiguous_live_or_invalid_rows(self):
        self.f.send()
        for row in ("", self.row()+"\n"+self.row(), self.row(state="RUNNING"), self.row(code="x"),
                    self.row(elapsed="-1"), self.row(tres="cpu=8"), self.row(tres="gres/gpu=4,gres/gpu=8")):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.observe(row)
        self.assertIsNone(self.executor.status(self.f.req))

    def test_failed_never_approved(self):
        self.f.send()
        ident, _ = self.evidence.receive(self.f.bundle())
        self.assertFalse(self.observe(self.row(state="FAILED", code="0:0"))["eligible"])
        with self.assertRaisesRegex(ValueError, "Verified successful"):
            self.decide(ident)

    def test_completed_nonzero_exit_never_approved(self):
        self.f.send()
        self.assertFalse(self.observe(self.row(code="1:0"))["eligible"])

    def test_mismatched_gpu_count(self):
        self.f.send()
        self.assertFalse(self.observe(self.row(tres="gres/gpu=2"))["eligible"])

    def test_time_overrun_and_shared_budget(self):
        self.f.send()
        proof = self.observe(self.row(elapsed="601"))
        self.assertFalse(proof["eligible"])
        self.assertEqual(proof["excess_gpu_minutes"], 1)
        view = BudgetView(self.f.training, self.f.mn5).snapshot()
        self.assertEqual(view["evaluation_excess_gpu_minutes"], 1)
        self.assertEqual(view["original_reserved_gpu_minutes"], 40)
        self.assertEqual(view["charged_gpu_minutes"], 41)
        self.assertEqual(view["remaining_gpu_minutes"], 59)
        with self.assertRaisesRegex(ValueError, "Cumulative reservation budget"):
            self.f.training.reserve("train", 60, 100)

    def test_zero_seconds_not_eligible(self):
        self.f.send()
        self.assertFalse(self.observe(self.row(elapsed="0"))["eligible"])

    def test_lost_ack_recovered_without_resubmit(self):
        self.f.gpu_adapter.submit.side_effect = RuntimeError("lost ack")
        with self.assertRaises(RuntimeError):
            self.f.send()
        self.assertEqual(self.f.dispatcher.status(self.f.req)["state"], "SUBMITTING")
        with self.assertRaises(ValueError):
            self.observe(self.row(request="2"*64))
        self.assertEqual(self.f.dispatcher.status(self.f.req)["state"], "SUBMITTING")
        self.assertTrue(self.observe()["eligible"])
        self.assertEqual(self.f.dispatcher.status(self.f.req)["job_id"], "700")
        self.assertEqual(self.f.gpu_adapter.submit.call_count, 1)
        self.assertEqual(BudgetView(self.f.training,self.f.mn5).snapshot()["evaluation_unconfirmed_gpu_minutes"], 0)

    def test_duplicate_training_job_blocks_recovery(self):
        self.f.gpu_adapter.submit.side_effect = RuntimeError("lost ack")
        with self.assertRaises(RuntimeError):
            self.f.send()
        self.f.training.reserve("training", 10, 100)
        self.f.training.record("training", "700")
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.observe()
        self.assertEqual(self.f.dispatcher.status(self.f.req)["state"], "SUBMITTING")

    def test_idempotent_and_conflicting_terminal(self):
        self.f.send()
        first = self.observe()
        self.assertEqual(self.observe(), first)
        with self.assertRaisesRegex(ValueError, "Conflicting terminal"):
            self.observe(self.row(elapsed="62"))
        self.assertEqual(self.executor.status(self.f.req), first)

    def test_offline_before_and_during_read(self):
        self.f.send()
        self.f.policy.set(False)
        with self.assertRaisesRegex(RuntimeError, "offline policy"):
            self.observe()
        self.transport.run.assert_not_called()
        self.f.policy.set(True)
        def run(*_):
            self.f.policy.set(False)
            return self.row()
        self.transport.run.side_effect = run
        with self.assertRaisesRegex(ValueError, "Remote operations disabled"):
            self.observe()
        self.assertIsNone(self.executor.status(self.f.req))

    def test_claim_changes_during_read(self):
        self.f.send()
        def run(*_):
            with sqlite3.connect(self.f.path) as db:
                db.execute("UPDATE evolution_execution_claims SET job_id='701' WHERE request_id=?", (self.f.req,))
            return self.row()
        self.transport.run.side_effect = run
        with self.assertRaisesRegex(ValueError, "claim changed"):
            self.observe()

    def test_plan_and_observation_tampering(self):
        self.f.send()
        ident, _ = self.evidence.receive(self.f.bundle())
        self.observe()
        self.decide(ident)
        with sqlite3.connect(self.f.path) as db:
            db.execute("UPDATE evolution_execution_observations SET payload='{}'")
        with self.assertRaises((ValueError, KeyError)):
            self.evidence.approved()
        with sqlite3.connect(self.f.path) as db:
            db.execute("UPDATE evolution_execution_claims SET plan_digest=?", ("0"*64,))
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            self.observe()

    def test_preexisting_managed_approval_not_rankable_without_observation(self):
        self.f.send()
        ident, _ = self.evidence.receive(self.f.bundle())
        with sqlite3.connect(self.f.path) as db:
            db.execute("INSERT INTO evolution_decisions(bundle,decision,actor,reason) VALUES (?,'approve','old','legacy')", (ident,))
        with self.assertRaisesRegex(ValueError, "Verified successful"):
            self.evidence.approved()
        self.evidence.decide(ident, "revoke", actor="operator", reason="no scheduler evidence")
        self.assertEqual(self.evidence.approved(), {})

    def test_tpu_claim_not_verified_by_slurm(self):
        self.f.send(self.f.req_tpu)
        with self.assertRaisesRegex(ValueError, "Managed MN5"):
            self.observe(request=self.f.req_tpu)
        self.transport.run.assert_not_called()
        from services.training.evolution_execution import require_completed
        with sqlite3.connect(self.f.path) as db, self.assertRaisesRegex(ValueError, "TPU scheduler"):
            require_completed(db, self.f.req_tpu)

    def test_manual_evidence_compatibility(self):
        ident, _ = self.evidence.receive(self.f.bundle())
        self.decide(ident)
        self.assertIn(ident, self.evidence.approved())


if __name__ == "__main__":
    unittest.main()

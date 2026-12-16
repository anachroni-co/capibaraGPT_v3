import unittest
from unittest.mock import Mock
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution_journal"))
import test_journal
from services.training import evolution as e
from services.training.evolution_export import export_evolution,publish_evolution

class ExportTests(unittest.TestCase):
    def setUp(self):
        f=test_journal.JournalTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.path=f.path
        self.experiment="e"*32
        self.journal=f.journal
        self.ident=f.ident
        self.journal.receive(f.bundle)
        self.journal.decide(self.ident,"approve",actor="private actor",reason="secret reason")
        self.registry=Mock()
        self.registry._read_at_head.return_value="a"*40
    def export(self):
        return export_evolution(self.path,self.experiment)
    def publish(self,**kw):
        return publish_evolution(self.path,self.experiment,self.registry,
            **dict({"reviewed_digest":self.export()["sha256"]},**kw))
    def test_sanitized(self):
        item=self.export()
        self.assertEqual(item["sha256"],e.digest(item["payload"]))
        self.assertEqual(item,self.export())
        self.assertNotIn("private actor",str(item))
        self.assertNotIn("secret reason",str(item))
        self.assertNotIn("job_id",str(item))
        self.assertNotIn("profiles",str(item))
        self.assertEqual(item["payload"]["evaluations"][0]["bundle"],self.ident)
    def test_revocation(self):
        before=self.export()
        self.journal.decide(self.ident,"revoke",actor="operator",reason="review")
        after=self.export()
        self.assertNotEqual(before["sha256"],after["sha256"])
        self.assertEqual([x["decision"] for x in after["payload"]["evaluations"][0]["decisions"]],["approve","revoke"])
    def test_review_changed(self):
        with self.assertRaisesRegex(ValueError,"Reviewed export changed"):
            self.publish(reviewed_digest="9"*64)
        self.registry.verify_destination.assert_not_called()
    def test_existing(self):
        self.assertEqual(self.publish()["remote_commit"],"a"*40)
        self.registry.verify_destination.assert_called_once()
        self.registry._request.assert_not_called()
    def test_no_create(self):
        self.registry._read_at_head.return_value=None
        with self.assertRaisesRegex(ValueError,"No matching remote"):
            self.publish()
        self.registry._request.assert_not_called()
    def test_create(self):
        self.registry._read_at_head.side_effect=[None,"b"*40]
        self.registry._request.return_value.status_code=201
        self.assertEqual(self.publish(allow_create=True)["remote_commit"],"b"*40)
        self.assertEqual(self.registry._read_at_head.call_count,2)
        self.registry._request.assert_called_once()
    def test_unverified(self):
        self.registry._read_at_head.return_value=None
        self.registry._request.return_value.status_code=201
        with self.assertRaisesRegex(ValueError,"not verified"):
            self.publish(allow_create=True)

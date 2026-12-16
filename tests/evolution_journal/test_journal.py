import tempfile
import unittest
import sqlite3
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution_evidence"))
import test_evidence
from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_registry import EvolutionRegistry
from services.training.evolution_journal import EvidenceJournal

class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"studio.db"
        f=test_evidence.EvidenceTests()
        f.setUp()
        self.bundle=f.bundle
        self.ident=e.digest(self.bundle)
        ArtifactCatalog(self.path).register(f.node["artifact"],1,"local","/checkpoints/one")
        self.registry=EvolutionRegistry(self.path)
        self.registry.register(f.node,f.snapshots[f.node["snapshot"]])
        self.registry.plan(f.ident,f.spec,"marenostrum5",10,4)
        self.journal=EvidenceJournal(self.path)
    def decide(self, decision):
        return self.journal.decide(self.ident,decision,actor="operator",reason="review")
    def test_receive(self):
        self.assertEqual(self.journal.receive(self.bundle),(self.ident,True))
        self.assertEqual(self.journal.receive(self.bundle),(self.ident,False))
        self.assertEqual(self.journal.approved(),{})
    def test_approval_persistence(self):
        self.journal.receive(self.bundle)
        self.decide("approve")
        self.assertEqual(EvidenceJournal(self.path).approved(),{self.ident:self.bundle})
    def test_revocation(self):
        self.journal.receive(self.bundle)
        self.decide("approve")
        self.decide("revoke")
        self.assertEqual(self.journal.approved(),{})
        self.assertEqual([x["decision"] for x in self.journal.history(self.ident)],["approve","revoke"])
        self.decide("approve")
        self.assertIn(self.ident,self.journal.approved())
    def test_unknown(self):
        with self.assertRaisesRegex(ValueError,"Unknown bundle"):
            self.decide("approve")
    def test_unregistered_request(self):
        self.bundle["request"]["max_minutes"]=11
        with self.assertRaisesRegex(ValueError,"Request not registered"):
            self.journal.receive(self.bundle)
    def test_invalid_receipt(self):
        self.bundle["restore"]["restore_verified"]=False
        with self.assertRaisesRegex(ValueError,"Restore evidence incomplete"):
            self.journal.receive(self.bundle)
    def test_duplicate_decision(self):
        self.journal.receive(self.bundle)
        with self.assertRaisesRegex(ValueError,"No active approval"):
            self.decide("revoke")
        self.decide("approve")
        with self.assertRaisesRegex(ValueError,"Decision already active"):
            self.decide("approve")
    def test_tamper(self):
        self.journal.receive(self.bundle)
        self.decide("approve")
        self.bundle["report"]["scores"]["math"]=99
        import json
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE evolution_bundles SET payload=? WHERE id=?",(json.dumps(self.bundle),self.ident))
        with self.assertRaisesRegex(ValueError,"Stored bundle mismatch"):
            self.journal.approved()

import contextlib
import io
import json
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution_journal"))
import test_journal
from services.training.evolution_cli import rank_registered, main

class CliTests(unittest.TestCase):
    def setUp(self):
        f=test_journal.JournalTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.path=f.path
        self.journal=f.journal
        self.bundle=f.bundle
        self.ident=f.ident
        self.checkpoint=f.bundle["request"]["checkpoint"]
        self.spec=test_journal.test_evidence.fixture()[1]
        self.selected={self.checkpoint:self.ident}
        self.journal.receive(self.bundle)
    def approve(self):
        self.journal.decide(self.ident,"approve",actor="operator",reason="review")
    def test_unapproved(self):
        with self.assertRaisesRegex(ValueError,"not actively approved"):
            rank_registered(self.path,self.spec,self.selected)
    def test_revoked(self):
        self.approve()
        self.journal.decide(self.ident,"revoke",actor="operator",reason="review")
        with self.assertRaisesRegex(ValueError,"not actively approved"):
            rank_registered(self.path,self.spec,self.selected)
    def test_rank(self):
        self.approve()
        result=rank_registered(self.path,self.spec,self.selected)
        self.assertEqual(result["approved_bundles"],self.selected)
        self.assertEqual(result["cohorts"][0]["champions"]["math"],self.checkpoint)
    def test_wrong_checkpoint(self):
        self.approve()
        with self.assertRaisesRegex(ValueError,"Bundle checkpoint mismatch"):
            rank_registered(self.path,self.spec,{"9"*64:self.ident})
    def test_explicit_selection(self):
        self.approve()
        self.assertEqual(rank_registered(self.path,self.spec,{})["approved_bundles"],{})
    def test_cli(self):
        self.approve()
        protocol=self.path.parent/"protocol.json"
        selected=self.path.parent/"selected.json"
        protocol.write_text(json.dumps(self.spec))
        selected.write_text(json.dumps(self.selected))
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["rank-registered",str(self.path),str(protocol),str(selected)])
        self.assertEqual(json.loads(out.getvalue())["approved_bundles"],self.selected)

import unittest
from services.training import evolution as e
from services.training.evolution_evidence import runtime_selection
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evolution'))
from test_evolution import fixture

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        records,self.spec,_,self.snapshots=fixture()
        self.node=dict(records[0],kind="full_state")
        self.ident=e.checkpoint(self.node)
        self.job=e.request(self.ident,self.node,self.spec,"marenostrum5",10,4)
        self.report={"version":1,"request":e.digest(self.job),"checkpoint":self.ident,
                     "artifact":self.node["artifact"],"protocol":e.protocol(self.spec),
                     "target":"marenostrum5","job_id":"123","integrity_ok":True,
                     "finite_ok":True,"regression_ok":True,"scores":{"math":90,"code":90}}
        self.restore={"version":1,"artifact":self.node["artifact"],"step":1,
                      "byte_integrity_verified":True,"restore_verified":True,"finite_verified":False}
        self.numeric={"version":1,"artifact":self.node["artifact"],"schema":self.node["tensors"],
                      "elements":3,"profiles":{"p":{"elements":3,"nan":0,"inf":0,"zeros":1,"min":-1,"max":1}},
                      "finite_verified":True}
        self.bundle={"request":self.job,"report":self.report,"restore":self.restore,"numeric":self.numeric}
    def rank(self, approved=None):
        return runtime_selection([self.node],self.spec,{self.ident:self.bundle},
            {e.digest(self.bundle)} if approved is None else approved,self.snapshots)
    def test_approved(self):
        r=self.rank()
        self.assertEqual(r["cohorts"][0]["champions"]["math"],self.ident)
        self.assertEqual(r["approved_bundles"][self.ident],e.digest(self.bundle))
    def test_unapproved(self):
        with self.assertRaisesRegex(ValueError,"not independently approved"):
            self.rank(set())
    def test_tamper(self):
        approved={e.digest(self.bundle)}
        self.report["scores"]["math"]=99
        with self.assertRaisesRegex(ValueError,"not independently approved"):
            self.rank(approved)
    def test_artifact(self):
        self.numeric["artifact"]="9"*64
        with self.assertRaisesRegex(ValueError,"artifact mismatch"):
            self.rank()
    def test_step(self):
        self.restore["step"]=2
        with self.assertRaisesRegex(ValueError,"step mismatch"):
            self.rank()
    def test_restore(self):
        self.restore["restore_verified"]=False
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.rank()
    def test_schema(self):
        self.numeric["schema"]="9"*64
        with self.assertRaisesRegex(ValueError,"schema mismatch"):
            self.rank()
    def test_finite(self):
        self.numeric["profiles"]["p"]["nan"]=1
        with self.assertRaisesRegex(ValueError,"Numeric gate mismatch"):
            self.rank()
        self.numeric["finite_verified"]=False
        with self.assertRaisesRegex(ValueError,"Report gate mismatch"):
            self.rank()
        self.report["finite_ok"]=False
        self.assertIn(self.ident,self.rank()["rejected"])
    def test_counts(self):
        self.numeric["elements"]=4
        with self.assertRaisesRegex(ValueError,"count mismatch"):
            self.rank()

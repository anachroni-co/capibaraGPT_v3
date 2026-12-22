import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution"))
from test_evolution import fixture
from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_registry import EvolutionRegistry
from services.training.evolution_ingest import reconcile

class IngestTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path=Path(tmp.name)/"studio.db"
        self.catalog=ArtifactCatalog(path)
        self.registry=EvolutionRegistry(path)
        records,self.spec,_,snapshots=fixture()
        self.node=records[0]
        self.snapshot=snapshots[self.node["snapshot"]]
        self.catalog.register(self.node["artifact"],1,"local","/checkpoints/one")
        self.descriptors={(1,1):[self.node]}
        self.plan={"spec":self.spec,"target":"marenostrum5","max_minutes":10,"devices":4}
    def tick(self, snapshot=None, descriptors=None):
        return reconcile(self.registry,self.snapshot if snapshot is None else snapshot,
                         self.descriptors if descriptors is None else descriptors,evaluation=self.plan)
    def test_replay(self):
        a=self.tick()
        b=self.tick()
        self.assertEqual(a["registered"],[e.checkpoint(self.node)])
        self.assertEqual(b["existing"],a["registered"])
        self.assertEqual(a["requests"],b["requests"])
    def test_new_snapshot(self):
        a=self.tick()
        b=self.tick(dict(self.snapshot,observed_at="later"))
        self.assertEqual(b["existing"],a["registered"])
        self.assertEqual(len(self.registry.inventory()[0]),1)
    def test_pending(self):
        r=self.tick(descriptors={})
        self.assertEqual(r["pending"],[{"attempt":1,"step":1}])
        self.assertEqual(r["requests"],[])
    def test_conflict(self):
        self.tick()
        with self.assertRaisesRegex(ValueError,"Conflicting observed descriptor"):
            self.tick(descriptors={(1,1):[dict(self.node,purposes=["math"])]})
    def test_unobserved(self):
        with self.assertRaisesRegex(ValueError,"Descriptor not observed"):
            self.tick(descriptors={(1,2):[self.node]})
    def test_duplicate_kind(self):
        with self.assertRaisesRegex(ValueError,"Duplicate descriptor kind"):
            self.tick(descriptors={(1,1):[self.node,self.node]})
    def test_wrong_identity(self):
        with self.assertRaisesRegex(ValueError,"Observation identity mismatch"):
            self.tick(descriptors={(1,1):[dict(self.node,step=2)]})

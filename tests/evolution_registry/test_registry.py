import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"evolution"))
from test_evolution import fixture
from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_registry import EvolutionRegistry

class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"studio.db"
        self.catalog=ArtifactCatalog(self.path)
        self.registry=EvolutionRegistry(self.path)
        self.records,self.spec,_,self.snapshots=fixture()
    def register(self,n):
        return self.registry.register(n,self.snapshots[n["snapshot"]])
    def catalogued(self,n):
        self.catalog.register(n["artifact"],1,"local","/checkpoints/"+n["artifact"])
    def test_persistence(self):
        n=self.records[0]
        self.catalogued(n)
        self.assertEqual(self.register(n),(e.checkpoint(n),True))
        self.registry=EvolutionRegistry(self.path)
        self.assertEqual(self.register(n),(e.checkpoint(n),False))
        self.assertEqual(self.registry.inventory(),([n],{n["snapshot"]:self.snapshots[n["snapshot"]]}))
    def test_missing_artifact(self):
        with self.assertRaisesRegex(ValueError,"not catalogued"):
            self.register(self.records[0])
    def test_missing_parent(self):
        n=self.records[1]
        self.catalogued(n)
        with self.assertRaisesRegex(ValueError,"Unknown parent"):
            self.register(n)
        self.assertEqual(self.registry.inventory(),([],{}))
    def test_conflict(self):
        n=self.records[0]
        self.catalogued(n)
        self.register(n)
        alias=dict(n,artifact="9"*64)
        self.catalogued(alias)
        with self.assertRaisesRegex(ValueError,"Conflicting checkpoint"):
            self.register(alias)
    def test_snapshot(self):
        n=self.records[0]
        self.catalogued(n)
        with self.assertRaisesRegex(ValueError,"Snapshot mismatch"):
            self.registry.register(n,self.snapshots[self.records[1]["snapshot"]])
    def test_plan(self):
        n=self.records[0]
        self.catalogued(n)
        ident,_=self.register(n)
        key,new=self.registry.plan(ident,self.spec,"marenostrum5",10,4)
        self.assertTrue(new)
        self.assertEqual(key,e.digest(e.request(ident,n,self.spec,"marenostrum5",10,4)))
        self.assertEqual(EvolutionRegistry(self.path).plan(ident,self.spec,"marenostrum5",10,4),(key,False))
    def test_unknown_plan(self):
        with self.assertRaisesRegex(ValueError,"not registered"):
            self.registry.plan("a"*64,self.spec,"marenostrum5",10,4)

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_store import EvolutionStore
from test_evolution import fixture


class EvolutionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "studio.db"
        self.catalog = ArtifactCatalog(self.path)
        self.store = EvolutionStore(self.path)
        self.records, self.spec, self.evidence, self.snapshots = fixture()
        for n in self.records:
            self.catalog.register(n["artifact"], 10, "local", "/trusted/" + n["artifact"])

    def register(self):
        return self.store.register(self.records, self.snapshots)

    def approve(self, node):
        entry = self.evidence[e.checkpoint(node)]
        return self.store.approve(self.spec, entry["request"], entry["report"], e.digest(entry["report"]))

    def test_registration_reopen_and_history(self):
        self.assertEqual(len(self.register()), 4)
        self.assertEqual(self.register(), [])
        receipt = self.approve(self.records[1])
        again = EvolutionStore(self.path)
        rank = again.rank(self.spec, [receipt], self.snapshots)
        self.assertEqual(rank, again.history(rank["id"]))
        self.assertEqual(rank, again.rank(self.spec, [receipt], self.snapshots))
        self.assertEqual(len(rank["projection"]["unevaluated"]), 3)
        second = again.rank(self.spec, [receipt, self.approve(self.records[2])], self.snapshots)
        self.assertNotEqual(rank["id"], second["id"])
        self.assertEqual(again.history(rank["id"]), rank)

    def test_catalog_required_and_sample_rejected(self):
        unknown = dict(self.records[0], artifact="9"*64)
        with self.assertRaisesRegex(ValueError, "Artifact absent"):
            self.store.register([unknown], self.snapshots)
        other = self.path.with_name("empty.db")
        other.touch()
        with self.assertRaisesRegex(ValueError, "Existing Studio"):
            EvolutionStore(other)

    def test_batch_rollback_and_parent(self):
        with self.assertRaisesRegex(ValueError, "Unknown parent"):
            self.store.register(self.records[1:], self.snapshots)
        self.assertEqual(len(self.register()), 4)

    def test_approval_is_independent_and_pinned(self):
        self.register()
        entry = self.evidence[e.checkpoint(self.records[0])]
        with self.assertRaisesRegex(ValueError, "Approval digest mismatch"):
            self.store.approve(self.spec, entry["request"], entry["report"], "0"*64)
        with self.assertRaisesRegex(ValueError, "Unknown approved receipt"):
            self.store.rank(self.spec, ["0"*64], self.snapshots)

    def test_ambiguous_evaluation_selection(self):
        self.register()
        node = self.records[0]
        first = self.approve(node)
        self.evidence[e.checkpoint(node)]["report"]["job_id"] = "new-job"
        second = self.approve(node)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.store.rank(self.spec, [first, second], self.snapshots)
        self.assertNotEqual(first, second)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.store.rank(self.spec, [first, first], self.snapshots)

    def test_corrupt_history_fails_closed(self):
        self.register()
        rank = self.store.rank(self.spec, [], self.snapshots)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE evolution_rankings SET payload='{}' WHERE id=?", (rank["id"],))
        with self.assertRaisesRegex(ValueError, "Corrupt ranking"):
            self.store.history(rank["id"])

    def test_corrupt_receipt_fails_closed(self):
        self.register()
        receipt = self.approve(self.records[0])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE evolution_evaluations SET payload='{}' WHERE id=?", (receipt,))
        with self.assertRaisesRegex(ValueError, "Corrupt approved"):
            self.store.rank(self.spec, [receipt], self.snapshots)

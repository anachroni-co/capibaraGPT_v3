import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_restore import directory_inventory, verify_restore


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.directory = root / "checkpoint"
        self.directory.mkdir()
        self.weights = self.directory / "weights"
        self.weights.write_bytes(b"weights")
        manifest = {"version": 1, "files": directory_inventory(self.directory, max_bytes=100, max_files=10)}
        raw = json.dumps(manifest).encode()
        path = root / "manifest.json"
        path.write_bytes(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.catalog = ArtifactCatalog(root / "catalog.db")
        self.catalog.register(self.digest, len(raw), "local", str(path))
        self.restore = Mock(return_value=SimpleNamespace(step=2))
        self.metadata = {"dataset": "example"}

    def verify(self, **kw):
        with patch.dict("sys.modules", {"training.hpc.jax_checkpoint": SimpleNamespace(restore_full_state=self.restore)}):
            return verify_restore(self.catalog, self.digest, self.directory, None, self.metadata, 2,
                                  **dict({"owner": "local", "max_bytes": 100, "max_files": 10}, **kw))

    def test_receipt(self):
        state, receipt = self.verify()
        self.restore.assert_called_once_with(self.directory, None, self.metadata)
        self.assertEqual(state.step, 2)
        self.assertEqual(receipt["artifact"], self.digest)
        self.assertTrue(receipt["restore_verified"])
        self.assertFalse(receipt["finite_verified"])

    def test_corruption(self):
        self.weights.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Directory manifest mismatch"):
            self.verify()
        self.restore.assert_not_called()

    def test_extra_file(self):
        (self.directory / "extra").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Directory manifest mismatch"):
            self.verify()

    def test_wrong_step(self):
        self.restore.return_value.step = 3
        with self.assertRaisesRegex(ValueError, "Restored step mismatch"):
            self.verify()

    def test_changed_during_restore(self):
        def change(*args):
            self.weights.write_bytes(b"corrupt")
            return SimpleNamespace(step=2)
        self.restore.side_effect = change
        with self.assertRaisesRegex(ValueError, "Directory changed during restore"):
            self.verify()

    def test_restore_failure(self):
        self.restore.side_effect = RuntimeError("Orbax failure")
        with self.assertRaisesRegex(RuntimeError, "Orbax failure"):
            self.verify()

    def test_budget(self):
        with self.assertRaisesRegex(ValueError, "Byte budget exceeded"):
            self.verify(max_bytes=6)

    def test_symlink(self):
        (self.directory / "link").symlink_to(self.weights)
        with self.assertRaisesRegex(ValueError, "Nonregular checkpoint entry"):
            self.verify()

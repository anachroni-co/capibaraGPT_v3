import hashlib
import tempfile
import unittest
from pathlib import Path
from services.training.artifact_catalog import ArtifactCatalog
from services.training.checkpoint_integrity import verify_checkpoint_file


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.path = self.root / "weights.bin"
        self.path.write_bytes(b"weights")
        self.digest = hashlib.sha256(b"weights").hexdigest()
        self.catalog = ArtifactCatalog(self.root / "catalog.db")
        self.catalog.register(self.digest, 7, "local", str(self.path))

    def verify(self, **kw):
        return verify_checkpoint_file(self.catalog, self.digest,
                                      **dict({"owner": "local", "max_bytes": 7}, **kw))

    def test_valid_bytes_not_restore(self):
        result = self.verify()
        self.assertTrue(result["byte_integrity_verified"])
        self.assertFalse(result["restore_verified"])
        self.assertFalse(result["finite_verified"])

    def test_same_size_corruption(self):
        self.path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.verify()

    def test_budget(self):
        with self.assertRaisesRegex(ValueError, "byte budget"):
            self.verify(max_bytes=6)

    def test_owner(self):
        with self.assertRaisesRegex(ValueError, "Canonical artifact"):
            self.verify(owner="gpfs")

    def test_symlink(self):
        target = self.root / "other"
        self.path.rename(target)
        self.path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "Trusted regular path"):
            self.verify()

    def test_size(self):
        self.path.write_bytes(b"longer weights")
        with self.assertRaisesRegex(ValueError, "size or type"):
            self.verify(max_bytes=100)


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import tempfile
import unittest
import subprocess
import tarfile
import hashlib
from unittest.mock import patch

from services.training.source_snapshot import build_source_snapshot, inspect_source
from services.training.native_inputs import NativeInputs
from services.training.runtime_transfer import SourceTransfer, RuntimeTransferQueue, configured_runtime_queue
from services.training.connectivity import Connectivity
from tests.unit.test_hpc_runtime_transfer import FakeTransfer


class SourceSnapshotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "ci@example.invalid")
        self.git("config", "user.name", "CI")
        (self.repo / "main.py").write_text("print('synthetic')\n")
        self.git("add", "main.py")
        self.git("commit", "-qm", "test source")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def test_exact_pinned_archive_without_git_metadata(self):
        first = inspect_source(self.repo)
        archive = self.base / "source.tar"
        self.assertEqual(first, build_source_snapshot(self.repo, archive))
        self.assertEqual(first["commit"], self.git("rev-parse", "HEAD"))
        with tarfile.open(archive, "r:") as stream:
            self.assertEqual(stream.getnames(), ["main.py"])
        self.assertNotIn(str(self.repo), str(first))

    def test_archive_sha256_without_python311_file_digest(self):
        archive = self.base / "source.tar"
        with patch("hashlib.file_digest", create=True, side_effect=AssertionError("Python 3.11-only API")):
            manifest = build_source_snapshot(self.repo, archive)
        self.assertEqual(manifest["archive_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_dirty_and_untracked_source_rejected(self):
        (self.repo / "untracked.txt").write_text("unapproved")
        with self.assertRaisesRegex(ValueError, "clean"):
            inspect_source(self.repo)
        (self.repo / "untracked.txt").unlink()
        (self.repo / "main.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "clean"):
            inspect_source(self.repo)

    def test_symlinks_and_export_changes_rejected(self):
        link = self.repo / "link"
        link.symlink_to("main.py")
        self.git("add", "link")
        self.git("commit", "-qm", "link")
        with self.assertRaisesRegex(ValueError, "Unsupported Git entry"):
            inspect_source(self.repo)
        self.git("rm", "link")
        (self.repo / ".gitattributes").write_text("main.py export-ignore\n")
        self.git("add", ".gitattributes")
        self.git("commit", "-qm", "export")
        with self.assertRaisesRegex(ValueError, "omitted tracked files"):
            inspect_source(self.repo)

    def test_source_registration_transfer_and_revision_change(self):
        native = NativeInputs(self.base / "db")
        ident = native.register("source", [str(self.repo)])[0]
        self.assertEqual(native.sources()[0]["commit"], self.git("rev-parse", "HEAD"))
        self.assertNotIn(str(self.repo), str(native.sources()))
        remote = FakeTransfer()
        queue = RuntimeTransferQueue(None, source_transfer=SourceTransfer(native, remote, "/gpfs/source", 1000000))
        task = queue.enqueue(ident, confirmed=True, quota_reviewed=True)
        self.assertEqual(remote.uploads, 0)
        self.assertEqual(queue.run_one(), task)
        row = queue.list()[0]
        self.assertEqual(row["state"], "COMPLETED")
        self.assertEqual(row["receipt"]["commit"], self.git("rev-parse", "HEAD"))
        self.assertFalse(row["receipt"]["extracted"])
        self.assertEqual({p.split("/")[-1] for p in remote.files}, {"source.tar", "source-manifest.json"})
        (self.repo / "main.py").write_text("print('new')\n")
        self.git("add", "main.py")
        self.git("commit", "-qm", "new revision")
        with self.assertRaisesRegex(ValueError, "revision changed"):
            native.approved_source(ident, self.base / "new.tar")

    def test_separate_destination_roots_and_no_implicit_source_enablement(self):
        native = NativeInputs(self.base / "db")
        ident = native.register("source", [str(self.repo)])[0]
        from services.training.runtime_transfer import RuntimeTransfer
        queue = RuntimeTransferQueue(RuntimeTransfer(native, FakeTransfer(), "/gpfs/wheels", 1000000))
        with self.assertRaisesRegex(ValueError, "class not configured"):
            queue.enqueue(ident, confirmed=True, quota_reviewed=True)
        cfg = {"ssh_alias": "login", "transfer_ssh_alias": "transfer",
               "runtime_transfer_root": "/gpfs/wheels", "source_transfer_root": "/gpfs/wheels/source",
               "runtime_transfer_max_bytes": 1000000, "source_transfer_max_bytes": 1000000}
        with self.assertRaisesRegex(ValueError, "separate"):
            configured_runtime_queue(cfg, native, Connectivity(native.path))

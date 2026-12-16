from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import hashlib
import zipfile

from services.training.native_inputs import NativeInputs
from services.training.runtime_transfer import RuntimeTransfer, RuntimeTransferQueue
from services.training.runtime_wheelhouse import CANDIDATE_PACKAGES
from training.hpc.remote.ssh_client import SSHClient


class FakeTransfer:
    host_alias = "transfer-ci"

    def __init__(self):
        self.files = {}
        self.directories = set()
        self.uploads = 0
        self.fail_after = None

    def run(self, args):
        if args[0] == "find":
            prefix = args[1] + "/"
            return "\n".join(p.removeprefix(prefix) for p in self.files if p.startswith(prefix))
        script = args[2]
        if "mkdir -m 700" in script:
            dest = args[-1]
            if dest in self.directories:
                raise ValueError("Already exists")
            self.directories.add(dest)
            return ""
        if "sha256sum" in script:
            return hashlib.sha256(self.files[args[-1]]).hexdigest() + "  " + args[-1]
        if args[-1] in self.directories:
            return ""
        raise AssertionError("Unexpected remote operation")

    def upload_verified_file_new(self, target, source, expected):
        if self.fail_after == self.uploads:
            raise OSError("private failure")
        self.uploads += 1
        assert target not in self.files
        data = source.read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        self.files[target] = data

    def upload_new(self, target, content):
        assert target not in self.files
        self.files[target] = content.encode()


class RuntimeTransferTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name).resolve()
        wheelhouse = base / "wheels"
        wheelhouse.mkdir()
        for name, version in CANDIDATE_PACKAGES.items():
            n = name.replace("-", "_")
            with zipfile.ZipFile(wheelhouse / f"{n}-{version}-py3-none-any.whl", "w") as z:
                z.writestr(f"{n}-{version}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n\n")
        self.native = NativeInputs(base / "studio.db")
        self.ident = self.native.register("wheelhouse", [str(wheelhouse)])[0]
        self.remote = FakeTransfer()
        self.queue = RuntimeTransferQueue(RuntimeTransfer(self.native, self.remote, "/gpfs/runtime", 1000000))

    def test_explicit_upload_receipt_and_progress_no_retry(self):
        with self.assertRaises(ValueError):
            self.queue.enqueue(self.ident, confirmed=True)
        self.assertEqual(self.remote.uploads, 0)
        task = self.queue.enqueue(self.ident, confirmed=True, quota_reviewed=True)
        self.assertEqual(self.remote.uploads, 0)
        self.assertEqual(self.queue.run_one(), task)
        row = self.queue.list()[0]
        self.assertEqual(row["state"], "COMPLETED")
        self.assertEqual(row["approved_bytes"], row["verified_bytes"])
        self.assertEqual(row["verified_files"], len(CANDIDATE_PACKAGES))
        self.assertTrue(row["receipt"]["verified"])
        self.assertFalse(row["receipt"]["installed"])
        self.assertNotIn("/gpfs", str(row))
        self.assertIsNone(self.queue.run_one())
        with self.assertRaises(ValueError):
            self.queue.enqueue(self.ident, confirmed=True, quota_reviewed=True)

    def test_interruption_blocks_and_verify_only_never_uploads(self):
        task = self.queue.enqueue(self.ident, confirmed=True, quota_reviewed=True)
        self.remote.fail_after = 1
        with self.assertRaises(OSError):
            self.queue.run_one()
        self.assertEqual(self.queue.list()[0]["state"], "UNCERTAIN")
        self.assertEqual(self.queue.list()[0]["verified_files"], 1)
        with self.assertRaises(ValueError):
            self.queue.run_one()
        with self.assertRaises(ValueError):
            self.queue.request_verify(task)
        self.queue.request_verify(task, remote_stopped=True)
        with self.assertRaises(KeyError):
            self.queue.run_one()
        self.assertEqual(self.remote.uploads, 1)
        self.assertEqual(self.queue.list()[0]["state"], "UNCERTAIN")

    def test_lost_receipt_can_be_verified_without_new_writes(self):
        import sqlite3
        task = self.queue.enqueue(self.ident, confirmed=True, quota_reviewed=True)
        self.queue.run_one()
        with sqlite3.connect(self.queue.path) as db:
            db.execute("UPDATE runtime_tasks SET state='UNCERTAIN',receipt=NULL WHERE id=?", (task,))
        self.queue.request_verify(task, remote_stopped=True)
        self.assertEqual(self.queue.run_one(), task)
        self.assertEqual(self.remote.uploads, len(CANDIDATE_PACKAGES))
        self.assertEqual(self.queue.list()[0]["state"], "COMPLETED")

    def test_changed_profile_and_invalid_root_block(self):
        task = self.queue.enqueue(self.ident, confirmed=True, quota_reviewed=True)
        self.queue.transfer.root = "/gpfs/different"
        with self.assertRaisesRegex(ValueError, "deployment changed"):
            self.queue.run_one()
        self.assertEqual(self.remote.uploads, 0)
        self.assertEqual(self.queue.list()[0]["id"], task)
        with self.assertRaises(ValueError):
            RuntimeTransfer(self.native, self.remote, "/gpfs/../private", 10000)

    def test_verified_ssh_file_rejects_hash_mismatch_and_symlink(self):
        source, manifest = self.native.approved_wheelhouse(self.ident)
        file = source / manifest["files"][0]["filename"]
        client = SSHClient("transfer-ci")
        with patch("training.hpc.remote.ssh_client.subprocess.run") as run:
            with self.assertRaises(ValueError):
                client.upload_verified_file_new("/remote/file", file, "0" * 64)
            run.assert_not_called()
            link = source.parent / "link"
            link.symlink_to(file)
            with self.assertRaises(OSError):
                client.upload_verified_file_new("/remote/file", link, manifest["files"][0]["sha256"])
            run.assert_not_called()
            client.upload_verified_file_new("/remote/file", file, manifest["files"][0]["sha256"])
            args = run.call_args.args[0]
            self.assertIn("StrictHostKeyChecking=yes", args)
            self.assertIn("BatchMode=yes", args)

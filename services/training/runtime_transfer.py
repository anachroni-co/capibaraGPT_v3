"""Approved, immutable runtime staging; no environment installation or ownership move."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import re
import sqlite3
from contextlib import closing

from .connectivity import GuardedTransport
from .native_inputs import NativeInputs
from .runtime_wheelhouse import locked_requirements
from .worker_lock import worker_lock
from training.hpc.remote.ssh_client import SSHClient


_ID = re.compile(r"native-(wheelhouse|source)-(?:([a-f0-9]{40})-)?([a-f0-9]{64})")


def input_identity(ident):
    match = _ID.fullmatch(ident) if isinstance(ident, str) else None
    if not match or (match.group(1) == "source") != bool(match.group(2)):
        raise ValueError("Invalid approved artifact identity")
    return match.group(1), match.group(3)


def root_path(value):
    if (not isinstance(value, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", value)
            or ".." in PurePosixPath(value).parts or str(PurePosixPath(value)) != value
            or value.startswith("//")):
        raise ValueError("Canonical approved runtime root required")
    return value


class RuntimeTransfer:
    def __init__(self, native, transport, root, max_bytes):
        self.native, self.transport = native, transport
        self.root = root_path(root)
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Approved runtime transfer size limit required")
        self.max_bytes = max_bytes

    def _verify(self, path, digest):
        output = self.transport.run(["sh", "-c",
            'parent=$(dirname -- "$1"); canonical=$(realpath -e -- "$parent") && '
            'test "$canonical" = "$parent" && test -f "$1" && test ! -L "$1" && sha256sum -- "$1"',
            "studio-runtime", path])
        if output.split()[0:1] != [digest]:
            raise ValueError("Remote integrity mismatch")

    def _prepare(self, destination, verify_only):
        if verify_only:
            self.transport.run(["sh", "-c",
                'canonical=$(realpath -e -- "$1") && test "$canonical" = "$1" && test -d "$1"',
                "studio-runtime", destination])
        else:
            # Exclusive destination; an ambiguous previous staging is never overwritten.
            self.transport.run(["sh", "-c",
                'canonical=$(realpath -e -- "$1") && test "$canonical" = "$1" '
                '&& test -d "$1" && test -w "$1" && mkdir -m 700 -- "$2"',
                "studio-runtime", self.root, destination])

    def stage(self, ident, progress, *, verify_only=False):
        source, manifest = self.native.approved_wheelhouse(ident)
        if manifest["total_bytes"] > self.max_bytes:
            raise ValueError("Approved runtime transfer size exceeded")
        destination = f"{self.root}/{manifest['manifest_sha256']}"
        self._prepare(destination, verify_only)
        done, verified_bytes = 0, 0
        for record in manifest["files"]:
            target = f"{destination}/{record['filename']}"
            if not verify_only:
                self.transport.upload_verified_file_new(target, source / record["filename"], record["sha256"])
            self._verify(target, record["sha256"])
            done += 1
            verified_bytes += record["size_bytes"]
            progress(done, verified_bytes)
        # Publication markers follow verified wheels, never before them.
        metadata = {"wheelhouse-manifest.json": json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                    "requirements-lock.txt": locked_requirements(manifest)}
        for name, content in metadata.items():
            target = f"{destination}/{name}"
            if not verify_only:
                self.transport.upload_new(target, content)
            self._verify(target, hashlib.sha256(content.encode()).hexdigest())
        inventory = self.transport.run(["find", destination, "-mindepth", "1", "-maxdepth", "1", "-printf", "%f\\n"])
        if sorted(inventory.splitlines()) != sorted([r["filename"] for r in manifest["files"]] + list(metadata)):
            raise ValueError("Unexpected remote wheelhouse inventory")
        return {"manifest_sha256": manifest["manifest_sha256"], "verified_files": done,
                "verified_bytes": verified_bytes, "verified": True, "installed": False}


class SourceTransfer(RuntimeTransfer):
    """Stage an exact Git archive; never extract or run code on the cluster."""
    def stage(self, ident, progress, *, verify_only=False):
        with tempfile.TemporaryDirectory(prefix="studio-source-") as tmp:
            archive = Path(tmp) / "source.tar"
            manifest = self.native.approved_source(ident, archive)
            if manifest["total_bytes"] > self.max_bytes:
                raise ValueError("Approved source transfer size exceeded")
            destination = f"{self.root}/{manifest['manifest_sha256']}"
            self._prepare(destination, verify_only)
            target = f"{destination}/source.tar"
            if not verify_only:
                self.transport.upload_verified_file_new(target, archive, manifest["archive_sha256"])
            self._verify(target, manifest["archive_sha256"])
            progress(1, manifest["total_bytes"])
            data = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
            target = f"{destination}/source-manifest.json"
            if not verify_only:
                self.transport.upload_new(target, data)
            self._verify(target, hashlib.sha256(data.encode()).hexdigest())
            inventory = self.transport.run(["find", destination, "-mindepth", "1", "-maxdepth", "1", "-printf", "%f\\n"])
            if sorted(inventory.splitlines()) != ["source-manifest.json", "source.tar"]:
                raise ValueError("Unexpected remote source inventory")
            return {"manifest_sha256": manifest["manifest_sha256"], "commit": manifest["commit"],
                    "verified_files": 1, "verified_bytes": manifest["total_bytes"],
                    "verified": True, "extracted": False, "installed": False}


class RuntimeTransferQueue:
    """Same local SQLite authority and worker lock as dataset and CPU operations."""
    def __init__(self, transfer, *, source_transfer=None):
        self.transfer = transfer
        self.source_transfer = source_transfer
        primary = transfer or source_transfer
        if primary is None or any(t.native.path != primary.native.path for t in (transfer, source_transfer) if t):
            raise ValueError("Shared native input authority required")
        self.path = primary.native.path
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS runtime_tasks (
                id INTEGER PRIMARY KEY, input_id TEXT NOT NULL UNIQUE,
                destination_root TEXT NOT NULL, transfer_alias TEXT NOT NULL,
                approved_bytes INTEGER NOT NULL, state TEXT NOT NULL,
                action TEXT NOT NULL, verified_files INTEGER NOT NULL DEFAULT 0,
                verified_bytes INTEGER NOT NULL DEFAULT 0, receipt TEXT)""")

    def _transfer_for(self, ident):
        kind, _ = input_identity(ident)
        selected = self.source_transfer if kind == "source" else self.transfer
        if selected is None:
            raise ValueError("Transfer class not configured")
        return kind, selected

    def targets(self):
        return {kind: {"alias": t.transport.host_alias, "root": t.root, "max_bytes": t.max_bytes}
                for kind, t in (("wheelhouse", self.transfer), ("source", self.source_transfer)) if t is not None}

    def enqueue(self, ident, *, confirmed=False, quota_reviewed=False):
        kind, transfer = self._transfer_for(ident)
        if confirmed is not True or quota_reviewed is not True:
            raise ValueError("Explicit input, transfer and quota review required")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT size_bytes FROM native_inputs WHERE kind=? AND id=?", (kind, ident)).fetchone()
            if not row or row[0] > transfer.max_bytes:
                raise ValueError("Unknown input or approved transfer size exceeded")
            try:
                return db.execute("""INSERT INTO runtime_tasks
                    (input_id,destination_root,transfer_alias,approved_bytes,state,action)
                    VALUES (?,?,?,?,'QUEUED','stage')""",
                    (ident, transfer.root, transfer.transport.host_alias, row[0])).lastrowid
            except sqlite3.IntegrityError:
                raise ValueError("Existing runtime task; do not repeat transfer") from None

    def list(self, limit=50, offset=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT id,input_id,approved_bytes,state,action,verified_files,verified_bytes,receipt
                FROM runtime_tasks ORDER BY id DESC LIMIT ? OFFSET ?""", (limit, offset)).fetchall()
        return [{"id": r[0], "input_id": r[1], "approved_bytes": r[2], "state": r[3], "action": r[4],
                 "verified_files": r[5], "verified_bytes": r[6], "receipt": json.loads(r[7]) if r[7] else None}
                for r in rows]

    def _progress(self, task, files, count):
        with closing(sqlite3.connect(self.path)) as db, db:
            if db.execute("UPDATE runtime_tasks SET verified_files=?,verified_bytes=? WHERE id=? AND state='RUNNING'",
                          (files, count, task)).rowcount != 1:
                raise ValueError("Runtime task changed")

    def run_one(self):
        with worker_lock(self.path):
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM runtime_tasks WHERE state IN ('RUNNING','UNCERTAIN')").fetchone():
                    raise ValueError("Runtime operation requires reconciliation")
                row = db.execute("""SELECT id,input_id,destination_root,transfer_alias,approved_bytes,action
                    FROM runtime_tasks WHERE state='QUEUED' ORDER BY id LIMIT 1""").fetchone()
                if not row:
                    return None
                task, ident, root, alias, size, action = row
                _, transfer = self._transfer_for(ident)
                if (root, alias) != (transfer.root, transfer.transport.host_alias) or size > transfer.max_bytes:
                    raise ValueError("Transfer deployment changed")
                db.execute("UPDATE runtime_tasks SET state='RUNNING',verified_files=0,verified_bytes=0 WHERE id=?", (task,))
            try:
                receipt = transfer.stage(ident, lambda files, count: self._progress(task, files, count),
                                              verify_only=action == "verify")
                if (receipt.get("verified") is not True or receipt.get("manifest_sha256") != input_identity(ident)[1]
                        or receipt.get("verified_bytes") != size):
                    raise ValueError("Invalid runtime transfer receipt")
                with closing(sqlite3.connect(self.path)) as db, db:
                    if db.execute("UPDATE runtime_tasks SET state='COMPLETED',receipt=? WHERE id=? AND state='RUNNING'",
                                  (json.dumps(receipt), task)).rowcount != 1:
                        raise ValueError("Runtime task changed")
            except Exception:
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute("UPDATE runtime_tasks SET state='UNCERTAIN' WHERE id=? AND state='RUNNING'", (task,))
                raise
            return task

    def request_verify(self, task, *, remote_stopped=False):
        """Only re-read destination; never retry uploads after uncertainty."""
        if type(task) is not int or task < 1 or remote_stopped is not True:
            raise ValueError("Confirm previous remote process stopped")
        with worker_lock(self.path), closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT input_id FROM runtime_tasks WHERE id=?", (task,)).fetchone()
            if not row:
                raise ValueError("Unknown runtime task")
            _, transfer = self._transfer_for(row[0])
            if db.execute("""UPDATE runtime_tasks SET state='QUEUED',action='verify'
                WHERE id=? AND state IN ('UNCERTAIN','RUNNING') AND destination_root=? AND transfer_alias=?""",
                (task, transfer.root, transfer.transport.host_alias)).rowcount != 1:
                raise ValueError("No matching interrupted runtime transfer")
        return task


def configured_runtime_queue(cfg, native, policy):
    roots = {kind: root_path(cfg[key]) for kind, key in
             (("wheelhouse", "runtime_transfer_root"), ("source", "source_transfer_root")) if key in cfg}
    if not roots:
        return None
    alias = cfg.get("transfer_ssh_alias")
    if not alias or alias == cfg["ssh_alias"]:
        raise ValueError("Dedicated artifact transfer SSH alias required")
    approved = list(roots.values())
    if cfg.get("managed_dataset_root"):
        approved.append(cfg["managed_dataset_root"])
    paths = [PurePosixPath(p) for p in approved]
    for i, a in enumerate(paths):
        for b in paths[i+1:]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("Artifact and dataset staging roots must be separate")
    transport = GuardedTransport(SSHClient(alias), policy)
    runtime = RuntimeTransfer(native, transport, roots["wheelhouse"], cfg.get("runtime_transfer_max_bytes")) if "wheelhouse" in roots else None
    source = SourceTransfer(native, transport, roots["source"], cfg.get("source_transfer_max_bytes")) if "source" in roots else None
    return RuntimeTransferQueue(runtime, source_transfer=source)

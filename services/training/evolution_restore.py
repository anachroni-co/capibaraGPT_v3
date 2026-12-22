"""Operator-side Orbax verification; no scheduler or registry side effects."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from services.training.checkpoint_integrity import verify_checkpoint_file


def directory_inventory(root, *, max_bytes, max_files):
    root = Path(root)
    if not root.is_absolute() or any(p.is_symlink() for p in (root, *root.parents)) or not root.is_dir():
        raise ValueError("Trusted immutable directory required")
    if type(max_bytes) is not int or max_bytes <= 0 or type(max_files) is not int or max_files <= 0:
        raise ValueError("Invalid inventory budget")
    entries, total = [], 0
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise ValueError("Symlink in checkpoint")
        for name in files:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Nonregular checkpoint entry")
            if len(entries) >= max_files:
                raise ValueError("File budget exceeded")
            before = path.stat()
            h = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while block := stream.read(min(1024 * 1024, max_bytes - total + 1)):
                    size += len(block)
                    total += len(block)
                    if total > max_bytes:
                        raise ValueError("Byte budget exceeded")
                    h.update(block)
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) or size != before.st_size:
                raise ValueError("Checkpoint changed during inventory")
            entries.append({"path": path.relative_to(root).as_posix(), "size_bytes": size, "sha256": h.hexdigest()})
    if not entries:
        raise ValueError("Empty checkpoint")
    return sorted(entries, key=lambda e: e["path"])


def verify_restore(catalog, digest, directory, template, expected_metadata, expected_step,
                   *, owner, max_bytes, max_files, max_manifest_bytes=4*1024*1024):
    """Digest identifies the catalogued JSON manifest, not an individual tensor.

    Caller supplies trusted immutable directory, template and expected metadata.
    Run collectively on the owning runtime when required by Orbax.
    """
    if type(expected_step) is not int or expected_step <= 0:
        raise ValueError("Invalid expected step")
    verify_checkpoint_file(catalog, digest, owner=owner, max_bytes=max_manifest_bytes)
    manifest_path = Path(catalog.lookup(digest)["locator"])
    with manifest_path.open("rb") as stream:
        raw = stream.read(max_manifest_bytes + 1)
    if len(raw) > max_manifest_bytes or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Manifest changed")
    manifest = json.loads(raw)
    if type(manifest) is not dict or set(manifest) != {"version", "files"} or type(manifest["version"]) is not int or manifest["version"] != 1:
        raise ValueError("Invalid directory manifest")
    files = manifest["files"]
    if type(files) is not list or not files or len(files) > max_files:
        raise ValueError("Invalid file inventory")
    for entry in files:
        if type(entry) is not dict or set(entry) != {"path", "size_bytes", "sha256"}:
            raise ValueError("Invalid file entry")
        name = entry["path"]
        if not isinstance(name, str) or not name or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError("Invalid relative path")
        if type(entry["size_bytes"]) is not int or entry["size_bytes"] < 0:
            raise ValueError("Invalid file size")
    if directory_inventory(directory, max_bytes=max_bytes, max_files=max_files) != files:
        raise ValueError("Directory manifest mismatch")
    from training.hpc.jax_checkpoint import restore_full_state
    state = restore_full_state(directory, template, expected_metadata)
    if int(state.step) != expected_step:
        raise ValueError("Restored step mismatch")
    if directory_inventory(directory, max_bytes=max_bytes, max_files=max_files) != files:
        raise ValueError("Directory changed during restore")
    return state, {"version": 1, "artifact": digest, "step": expected_step,
                   "byte_integrity_verified": True, "restore_verified": True,
                   "finite_verified": False}

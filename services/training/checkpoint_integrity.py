"""Read-only byte verification of catalogued checkpoint files on their owning host.

Only operator-controlled immutable paths are supported. This does not restore
Orbax directories, deserialize weights, or establish numerical validity.
"""
import hashlib
import os
import stat
from pathlib import Path


def verify_checkpoint_file(catalog, digest, *, owner, max_bytes):
    if owner not in ("local", "gpfs"):
        raise ValueError("Verification must run on the physical owner")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Positive byte budget required")
    entry = catalog.lookup(digest)
    if not entry or entry["owner"] != owner or entry["sha256"] != digest:
        raise ValueError("Canonical artifact unavailable")
    if not 0 < entry["size_bytes"] <= max_bytes:
        raise ValueError("Artifact outside byte budget")
    path = Path(entry["locator"])
    if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Trusted regular path required")
    # Linux runtime: never follow a final symlink or block on a FIFO.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != entry["size_bytes"]:
            raise ValueError("Artifact size or type mismatch")
        h = hashlib.sha256()
        total = 0
        while block := stream.read(min(1024 * 1024, max_bytes - total + 1)):
            total += len(block)
            if total > max_bytes or total > entry["size_bytes"]:
                raise ValueError("Artifact exceeded budget")
            h.update(block)
        after = os.fstat(stream.fileno())
        current = path.stat(follow_symlinks=False)
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError("Artifact changed during verification")
        if total != entry["size_bytes"] or h.hexdigest() != digest:
            raise ValueError("Artifact digest mismatch")
    return {"version": 1, "artifact": digest, "size_bytes": total,
            "owner": owner, "byte_integrity_verified": True,
            "restore_verified": False, "finite_verified": False}

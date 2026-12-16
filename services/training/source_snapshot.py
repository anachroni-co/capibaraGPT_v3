"""Build a bounded, exact tracked-code Git snapshot without cloning or executing it."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile


MAX_SOURCE_BYTES = 256 * 1024**2
MAX_SOURCE_FILES = 20000
_SHA = re.compile(r"[a-f0-9]{40}")


def _safe_path(name):
    parts = PurePosixPath(name).parts
    return (bool(name) and not name.startswith("/") and "\\" not in name
            and all(part not in ("", ".", "..") and part.lower() != ".git" for part in name.split("/"))
            and all(ord(ch) >= 32 and ord(ch) != 127 for ch in name) and bool(parts))


def _git(root, *args, stdout=subprocess.PIPE):
    # Ignore ambient Git overrides, and disable executable fsmonitor/hooks.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null", GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(["git", "-C", str(root), "-c", "core.fsmonitor=false",
                             "-c", "core.hooksPath=/dev/null", "-c", "tar.umask=0022", *args],
                            env=env, stdout=stdout, stderr=subprocess.PIPE, check=True, timeout=60)
    return result.stdout


def _identity(root):
    if _git(root, "rev-parse", "--show-toplevel").decode().strip() != str(root):
        raise ValueError("Select the Git repository root")
    sha = _git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    if not _SHA.fullmatch(sha):
        raise ValueError("Expected complete Git commit SHA")
    if _git(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("Repository working tree must be clean")
    return sha


def _tree(root, sha):
    raw = _git(root, "ls-tree", "-r", "-l", "-z", sha)
    if len(raw) > 8 * 1024**2:
        raise ValueError("Source tree exceeds review limit")
    records, total = {}, 0
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, kind, blob, size = header.decode().split()
        name = name.decode("utf-8")
        if (mode not in ("100644", "100755") or kind != "blob" or not _SHA.fullmatch(blob)
                or not _safe_path(name) or name in records):
            raise ValueError("Unsupported Git entry (symlink, submodule or unsafe path)")
        size = int(size)
        total += size
        records[name] = (blob, size, mode)
        if len(records) > MAX_SOURCE_FILES or total > MAX_SOURCE_BYTES:
            raise ValueError("Source tree exceeds review limit")
    if not records:
        raise ValueError("Repository has no tracked source files")
    return records


def build_source_snapshot(directory, archive_path):
    root, archive_path = Path(directory), Path(archive_path)
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Canonical repository directory required")
    sha = _identity(root)
    records = _tree(root, sha)
    # Caller supplies a new private temporary file, outside repository.
    if root == archive_path or root in archive_path.parents:
        raise ValueError("Snapshot must be outside source repository")
    with archive_path.open("xb") as stream:
        _git(root, "archive", "--format=tar", sha, stdout=stream)
    size = archive_path.stat().st_size
    if not 0 < size <= MAX_SOURCE_BYTES + 32 * 1024**2:
        raise ValueError("Source archive exceeds review limit")
    # Verify exact Git blob bytes; reject export-ignore/export-subst changes.
    observed = set()
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive:
            if not _safe_path(member.name.rstrip("/")):
                raise ValueError("Unsafe source archive path")
            if member.isdir():
                continue
            if (not member.isfile() or member.name not in records
                    or member.name in observed):
                raise ValueError("Unexpected source archive member")
            blob, length, mode = records[member.name]
            if member.size != length or bool(member.mode & 0o111) != (mode == "100755"):
                raise ValueError("Source archive metadata differs from Git tree")
            digest = hashlib.sha1(f"blob {length}\0".encode(), usedforsecurity=False)
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != blob:
                raise ValueError("Source archive content differs from Git tree")
            observed.add(member.name)
    if observed != set(records) or _identity(root) != sha:
        raise ValueError("Source revision changed or archive omitted tracked files")
    archive_hash = hashlib.sha256()
    with archive_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            archive_hash.update(block)
    digest = archive_hash.hexdigest()
    manifest = {"schema": "capibara-source-v1", "commit": sha, "worktree_clean": True,
                "archive_sha256": digest, "total_bytes": size, "tracked_files": len(records)}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**manifest, "manifest_sha256": digest}


def inspect_source(directory):
    with tempfile.TemporaryDirectory(prefix="studio-source-") as tmp:
        return build_source_snapshot(directory, Path(tmp) / "source.tar")

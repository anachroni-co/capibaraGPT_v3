"""Local-only candidate wheelhouse fingerprint and hash-locked requirements.

No network, package install, extraction, remote dispatch, or filesystem writes.
The caller supplies an operator-approved absolute directory, not a browser path.
"""
import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import zipfile


CANDIDATE_PACKAGES = {
    "jax": "0.4.38", "jaxlib": "0.4.38", "flax": "0.10.2", "optax": "0.2.4",
    "orbax-checkpoint": "0.11.5", "numpy": "1.26.4",
    "jax-cuda12-plugin": "0.4.38", "jax-cuda12-pjrt": "0.4.38",
}
MAX_WHEELS = 256
MAX_TOTAL_BYTES = 32 * 1024**3
MAX_WHEEL_BYTES = 8 * 1024**3
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!_]{0,79}")
_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+!-]{0,239}\.whl")


def normalize(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Invalid wheel distribution name")
    return re.sub(r"[-_.]+", "-", name).lower()


def stable_stat(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def fingerprint_wheel(path):
    if not _FILENAME.fullmatch(path.name):
        raise ValueError("Invalid wheel filename")
    parts = path.name[:-4].split("-")
    if len(parts) not in (5, 6):
        raise ValueError("Unexpected wheel filename format")
    distribution, version = normalize(parts[0]), parts[1]
    if not _VERSION.fullmatch(version):
        raise ValueError("Invalid wheel version")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or not 1 <= before.st_size <= MAX_WHEEL_BYTES:
            raise ValueError("Unsupported wheel file size or type")
        with zipfile.ZipFile(stream) as archive:
            metadata = [entry for entry in archive.infolist()
                        if entry.filename.count("/") == 1 and entry.filename.endswith(".dist-info/METADATA")]
            if len(metadata) != 1 or not 1 <= metadata[0].file_size <= 65536:
                raise ValueError("Unexpected wheel metadata")
            with archive.open(metadata[0]) as member:
                raw = member.read(65537)
            if len(raw) > 65536:
                raise ValueError("Wheel metadata too large")
            fields = BytesParser().parsebytes(raw, headersonly=True)
            if (len(fields.get_all("Name", [])) != 1 or len(fields.get_all("Version", [])) != 1 or
                    normalize(fields["Name"]) != distribution or fields["Version"] != version):
                raise ValueError("Wheel metadata does not match filename")
        stream.seek(0)
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        if stable_stat(before) != stable_stat(os.fstat(stream.fileno())) or stable_stat(before) != stable_stat(path.lstat()):
            raise ValueError("Wheel changed during fingerprinting")
    return {"filename": path.name, "distribution": distribution, "version": version,
            "size_bytes": before.st_size, "sha256": sha.hexdigest()}


def build_manifest(directory):
    root = Path(directory)
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Approved canonical wheelhouse directory required")
    files = []
    total = 0
    for path in root.iterdir():
        if path.suffix != ".whl" or path.is_symlink() or not path.is_file():
            raise ValueError("Wheelhouse must contain only regular wheel files")
        total += path.stat().st_size
        files.append(path)
        if len(files) > MAX_WHEELS or total > MAX_TOTAL_BYTES:
            raise ValueError("Wheelhouse exceeds local review limits")
    if not files:
        raise ValueError("Empty wheelhouse")
    records = [fingerprint_wheel(p) for p in sorted(files)]
    if {p.name for p in root.iterdir()} != {r["filename"] for r in records}:
        raise ValueError("Wheelhouse inventory changed during fingerprinting")
    total = sum(r["size_bytes"] for r in records)
    if total > MAX_TOTAL_BYTES:
        raise ValueError("Wheelhouse exceeds local review limits")
    packages = {r["distribution"]: r["version"] for r in records}
    if len(packages) != len(records):
        raise ValueError("Select exactly one wheel per distribution")
    missing = sorted(name for name, version in CANDIDATE_PACKAGES.items() if packages.get(name) != version)
    if missing:
        raise ValueError("Candidate wheel versions missing or incompatible: " + ", ".join(missing))
    manifest = {"schema": "capibara-wheelhouse-v1", "candidate": "jax-cuda12-python311",
                "files": records, "total_bytes": total,
                "dependency_closure_verified": False, "runtime_verified": False}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**manifest, "manifest_sha256": digest}


def locked_requirements(manifest):
    return "\n".join(f"{r['distribution']}=={r['version']} --hash=sha256:{r['sha256']}"
                     for r in sorted(manifest["files"], key=lambda r: r["distribution"])) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Canonical local wheelhouse directory")
    parser.add_argument("--format", choices=("manifest", "lock", "bundle"), default="manifest")
    args = parser.parse_args()
    manifest = build_manifest(args.directory)
    if args.format == "lock":
        print(locked_requirements(manifest), end="")
    else:
        payload = {"manifest": manifest, "requirements_lock": locked_requirements(manifest)} if args.format == "bundle" else manifest
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Strict, opt-in Pallas correctness gate on one allocated TPU or GPU."""
import argparse
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def clean_git_revision():
    """Identify a clean tracked checkout, not a caller-declared revision."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      text=True, timeout=10).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
            text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot verify Git checkout") from exc
    if changes or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Requires a clean Git checkout for native evidence")
    return sha


EXPECTED_CASES = 7  # original forward + two VJPs + four mask/reset cases


class NativeAudit:
    """Track test outcomes without accepting skips, xfails or empty selection."""

    def __init__(self):
        self.selected = set()
        self.passed = set()
        self.problems = []

    def pytest_collection_finish(self, session):
        self.selected = {item.nodeid for item in session.items}

    def pytest_runtest_logreport(self, report):
        if report.skipped or report.failed or getattr(report, "wasxfail", False):
            self.problems.append(
                {"test": report.nodeid, "phase": report.when, "outcome": report.outcome}
            )
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def accepted(self, exit_code, target):
        return (
            exit_code == 0
            and not self.problems
            and len(self.selected) == EXPECTED_CASES
            and self.selected == self.passed
            and all(f"native_{target}" in node for node in self.selected)
        )


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("tpu", "gpu"), required=True)
    parser.add_argument("--device-kind", required=True, help="Exact JAX device_kind")
    parser.add_argument("--runtime-id", required=True,
                        help="Commit, driver/libtpu and runtime configuration")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import jax
    import jaxlib
    import pytest

    devices = jax.local_devices()
    versions = {"jax": jax.__version__, "jaxlib": jaxlib.__version__,
                "libtpu": package_version("libtpu")}
    actual = [dict(platform=d.platform, device_kind=d.device_kind) for d in devices]
    report = dict(target=args.target, expected_device_kind=args.device_kind,
                  runtime_id=args.runtime_id, devices=actual, versions=versions,
                  accepted=False, scope="Capibara native correctness; not upstream reproducer")
    errors = []
    try:
        report["revision"] = clean_git_revision()
    except ValueError as exc:
        errors.append(str(exc))
    if not args.runtime_id.strip():
        errors.append("Runtime identity is empty")
    if len(devices) != 1 or jax.process_count() != 1:
        errors.append("Expose exactly one accelerator and one process")
    if jax.default_backend() != args.target or not devices or any(
        d.platform != args.target or d.device_kind != args.device_kind for d in devices
    ):
        errors.append("Actual backend/device does not match the requested target")
    if args.target == "tpu" and not versions["libtpu"]:
        errors.append("Installed libtpu package version is unknown")
    if errors:
        report["preflight_errors"] = errors
    else:
        audit = NativeAudit()
        root = Path(__file__).resolve().parents[1]
        exit_code = int(pytest.main([
            "-o", "addopts=", "-p", "no:cacheprovider",
            "-q", str(root / "tests/unit/test_pallas_scan.py"),
            "-k", f"native_{args.target}",
        ], plugins=[audit]))
        report.update(exit_code=exit_code, selected=sorted(audit.selected),
                      passed=sorted(audit.passed), problems=audit.problems,
                      accepted=audit.accepted(exit_code, args.target))
    # Do not silently overwrite an earlier experimental result.
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("GO: native Capibara correctness" if report["accepted"] else "NO-GO")
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproduce JAX #43652 and require Capibara native TPU correctness, offline."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.validate_pallas_native import EXPECTED_CASES

SOURCE_URL = "https://github.com/jax-ml/jax/issues/43652"
SOURCE_SHA256 = "8aea30ea15a33479495047f1ee92956ef0defc9d4dcff46df351aa306b3f4207"
MODES = {"native_bool": (), "native_int32": ("--i32",),
         "interpret_bool": ("--interpret",)}
REPETITIONS = 3
DEVICE_KIND = "TPU v5 lite"
ROOT = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"versions: (.+) \| device: (.+) \| flags: (bool|int32)( \| interpret)?")
PREFLIGHT = """
import importlib.metadata as md
import json
import jax
import jaxlib
devices = jax.local_devices()
try:
    libtpu = md.version("libtpu")
except md.PackageNotFoundError:
    libtpu = None
print("RD10_PREFLIGHT=" + json.dumps({
    "backend": jax.default_backend(), "process_count": jax.process_count(),
    "devices": [{"platform": d.platform, "device_kind": d.device_kind} for d in devices],
    "versions": {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "libtpu": libtpu}
}))
"""


def source_bytes(path):
    # Only normalize the transport line endings and a missing final newline.
    data = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if not data.endswith("\n"):
        data += "\n"
    canonical = data.encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != SOURCE_SHA256:
        raise ValueError("Reproducer digest does not match the reviewed issue snippet")
    return canonical


def run_command(args, cwd, timeout):
    def stringify(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")

    try:
        completed = subprocess.run(args, cwd=cwd, timeout=timeout, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", check=False)
        return dict(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr,
                    timed_out=False)
    except subprocess.TimeoutExpired as exc:
        return dict(exit_code=None, stdout=stringify(exc.stdout), stderr=stringify(exc.stderr),
                    timed_out=True)
    except OSError as exc:
        return dict(exit_code=None, stdout="", stderr=str(exc), timed_out=False)


def completed_ok(result):
    return result.get("exit_code") == 0 and result.get("timed_out") is False


def parse_preflight(result):
    if not completed_ok(result):
        raise ValueError("Device preflight failed")
    rows = [l.removeprefix("RD10_PREFLIGHT=") for l in result["stdout"].splitlines()
            if l.startswith("RD10_PREFLIGHT=")]
    if len(rows) != 1:
        raise ValueError("Missing or ambiguous device preflight")
    data = json.loads(rows[0])
    if not isinstance(data, dict):
        raise ValueError("Malformed device preflight")
    versions = data.get("versions", {})
    if (data.get("backend") != "tpu" or data.get("process_count") != 1
            or data.get("devices") != [{"platform": "tpu", "device_kind": DEVICE_KIND}]
            or not isinstance(versions, dict)
            or set(versions) != {"jax", "jaxlib", "libtpu"}
            or not all(isinstance(value, str) and value.strip() for value in versions.values())):
        raise ValueError("Requires one native TPU v5 lite, one process, known runtime versions")
    return data


def parse_versions(text):
    """Parse only the fixed three-key, single-quoted version mapping printed upstream."""
    if not text.startswith("{") or not text.endswith("}"):
        raise ValueError("Malformed version map")
    values = {}
    for entry in text[1:-1].split(","):
        match = re.fullmatch(r"\s*'(jax|jaxlib|libtpu)'\s*:\s*'([A-Za-z0-9._+!-]+)'\s*", entry)
        if match is None or match.group(1) in values:
            raise ValueError("Unexpected or duplicate version entry")
        values[match.group(1)] = match.group(2)
    if set(values) != {"jax", "jaxlib", "libtpu"}:
        raise ValueError("Incomplete version map")
    return values


def classify_repro(result, mode, versions):
    """Match identity AND exact published numerical outputs; not exit code alone."""
    if not completed_ok(result) or mode not in MODES:
        return "error"
    lines = [line.strip() for line in result["stdout"].splitlines()]
    headers = [HEADER.fullmatch(line) for line in lines if line.startswith("versions:")]
    if len(headers) != 1 or headers[0] is None:
        return "error"
    header = headers[0]
    try:
        reported = parse_versions(header.group(1))
    except ValueError:
        return "error"
    flags = "int32" if mode == "native_int32" else "bool"
    if (reported != versions or header.group(2) != DEVICE_KIND or header.group(3) != flags
            or bool(header.group(4)) != (mode == "interpret_bool")):
        return "error"
    zero = [line for line in lines if line.startswith("grid step 0")]
    one = [line for line in lines if line.startswith("grid step 1")]
    status = [line for line in lines if line in ("OK", "WRONG RESULT")]
    if zero != ["grid step 0 (expect 0.0): [0.]"]:
        return "error"
    if one == ["grid step 1 (expect 1.0): [1.]"] and status == ["OK"]:
        return "pass"
    if one == ["grid step 1 (expect 1.0): [0.]"] and status == ["WRONG RESULT"]:
        return "reported_wrong_value"
    return "error"


def upstream_status(rows):
    # Exactly three runs per mode, with no duplicates or missing attempts.
    expected = {(mode, rep) for mode in MODES for rep in range(1, REPETITIONS + 1)}
    actual = {(row["mode"], row["repetition"]) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        return "incomplete"
    outcomes = {mode: [row["outcome"] for row in rows if row["mode"] == mode] for mode in MODES}
    if all(value == "pass" for values in outcomes.values() for value in values):
        return "pass"
    if (all(value == "reported_wrong_value" for value in outcomes["native_bool"])
            and all(value == "pass" for mode in ("native_int32", "interpret_bool")
                    for value in outcomes[mode])):
        return "reported_regression_observed"
    return "fail"


def capibara_accepted(result, report, preflight, runtime_id):
    if not isinstance(report, dict):
        return False
    selected, passed = report.get("selected"), report.get("passed")
    return (
        completed_ok(result) and report.get("accepted") is True
        and report.get("exit_code") == 0 and report.get("problems") == []
        and report.get("target") == "tpu" and report.get("expected_device_kind") == DEVICE_KIND
        and report.get("runtime_id") == runtime_id
        and report.get("devices") == preflight["devices"]
        and report.get("versions") == preflight["versions"]
        and isinstance(selected, list) and isinstance(passed, list) and selected == passed
        and len(selected) == EXPECTED_CASES
        and all(isinstance(node, str) and "native_tpu" in node for node in selected)
        and len(set(selected)) == EXPECTED_CASES
    )


def run_campaign(repro, runtime_id, timeout, report):
    # The parent does not import JAX: only one child owns the TPU at a time.
    revision = run_command(["git", "rev-parse", "HEAD"], ROOT, 10)
    dirty = run_command(["git", "status", "--porcelain", "--untracked-files=no"], ROOT, 10)
    if (not completed_ok(revision) or not re.fullmatch(r"[0-9a-f]{40}", revision["stdout"].strip())
            or not completed_ok(dirty) or dirty["stdout"].strip()):
        raise ValueError("Run from a clean Git checkout for revision traceability")
    report["revision"] = revision["stdout"].strip()
    canonical = source_bytes(repro)
    report["source_sha256"] = SOURCE_SHA256
    with tempfile.TemporaryDirectory(prefix="capibara-rd10-") as directory:
        work = Path(directory)
        local_repro = work / "min_repro.py"
        local_repro.write_bytes(canonical)
        result = run_command([sys.executable, "-c", PREFLIGHT], work, timeout)
        report["preflight_process"] = result
        preflight = parse_preflight(result)
        report["preflight"] = preflight
        rows = report["reproductions"] = []
        # Rotate order over repetitions to avoid always running the same mode first.
        mode_names = tuple(MODES)
        for rep in range(1, REPETITIONS + 1):
            order = mode_names[rep - 1:] + mode_names[:rep - 1]
            for mode in order:
                process = run_command([sys.executable, str(local_repro), *MODES[mode]],
                                      work, timeout)
                rows.append(dict(mode=mode, repetition=rep, process=process,
                                 outcome=classify_repro(process, mode, preflight["versions"])))
                if rows[-1]["outcome"] == "error":
                    report["upstream_status"] = "incomplete"
                    return
        status = report["upstream_status"] = upstream_status(rows)
        if status != "pass":
            return
        native_path = work / "capibara-native.json"
        native = run_command([sys.executable, "-m", "scripts.validate_pallas_native",
                              "--target", "tpu", "--device-kind", DEVICE_KIND,
                              "--runtime-id", runtime_id, "--report", str(native_path)],
                             ROOT, 300)
        report["capibara_process"] = native
        if not native_path.is_file():
            raise ValueError("Native Capibara gate did not produce evidence")
        capibara = json.loads(native_path.read_text(encoding="utf-8"))
        report["capibara"] = capibara
        report["accepted"] = capibara_accepted(native, capibara, preflight, runtime_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro", type=Path, required=True, help="Reviewed local issue snippet")
    parser.add_argument("--runtime-id", required=True, help="Exact runtime configuration and loaded libtpu identity")
    parser.add_argument("--timeout", type=int, default=120, help="Per repro/preflight timeout in seconds (30–300)")
    parser.add_argument("--report", type=Path, required=True, help="New evidence JSON path")
    args = parser.parse_args()
    if not args.runtime_id.strip() or not 30 <= args.timeout <= 300:
        parser.error("Specify a nonempty runtime identity and timeout of 30–300 seconds")
    if args.report.exists():
        parser.error("Report already exists; choose a fresh path")
    report = dict(accepted=False, source=SOURCE_URL, expected_source_sha256=SOURCE_SHA256,
                  runtime_id=args.runtime_id, scope="RD-10 correctness only; no performance claim")
    try:
        run_campaign(args.repro, args.runtime_id, args.timeout, report)
    except (OSError, ValueError, UnicodeError) as exc:
        report["error"] = str(exc)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("GO: RD-10 and Capibara native correctness" if report["accepted"] else "NO-GO")
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

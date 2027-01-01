"""Offline, versioned scan evidence in the existing local SQLite database.

Only trusted local XLA benchmark reports are supported. This module does not
load profiles into the training runtime or attest remote hardware.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, fields
from math import isfinite
from statistics import median

from scan_profiles.distributed import (
    DISTRIBUTED_SCHEMA_VERSION, validate_distributed_target, validate_distributed_report,
    summarize_distributed,
)
from scan_profiles.policy import (
    ScanCapabilities, ScanMeasurement, ScanProfileKey, plan_scan, select_profiled_scan,
)

SCHEMA_VERSION = 1
MAX_REPORT_BYTES = 256 * 1024
MAX_SEEDS = 20
MIN_SEEDS = 3


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("Non-finite JSON constant")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_REPORT_BYTES:
        raise ValueError("Invalid evidence size")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                           parse_constant=_invalid_constant)
        canonical(value)  # Reject overflow to infinity, including diagnostics.
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid evidence JSON") from exc
    return value


def _exact(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError("Unexpected or missing schema fields")


def _positive_int(value):
    return type(value) is int and value > 0


def _label(value):
    return isinstance(value, str) and 0 < len(value) <= 1024 and all(
        c.isprintable() for c in value) and value == value.strip()


def _positive_number(value):
    return type(value) in (int, float) and 0 < value <= 1e9 and isfinite(value)


def runtime_identity(runtime_id, versions):
    return f"{runtime_id}|jax={versions['jax']}|jaxlib={versions['jaxlib']}"


def validate_target(target):
    if isinstance(target, dict) and target.get("schema_version") == DISTRIBUTED_SCHEMA_VERSION:
        return validate_distributed_target(target)
    return _validate_single_target(target)


def _validate_single_target(target):
    _exact(target, ("schema_version", "key", "environment", "coefficient_budget",
                    "requested_chunks", "repetitions"))
    if type(target["schema_version"]) is not int or target["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported profile schema")
    raw_key, env = target["key"], target["environment"]
    _exact(raw_key, (f.name for f in fields(ScanProfileKey)))
    _exact(env, ("revision", "runtime_id", "versions", "platform", "device_kind",
                 "process_count", "device_count"))
    versions = env["versions"]
    _exact(versions, ("jax", "jaxlib", "libtpu"))
    if (not _label(env["revision"]) or not re.fullmatch(r"[a-f0-9]{40}", env["revision"])
            or not _label(env["runtime_id"])
            or not all(_label(versions[x]) for x in ("jax", "jaxlib"))
            or (versions["libtpu"] is not None and not _label(versions["libtpu"]))
            or env["platform"] not in ("cpu", "gpu", "tpu")
            or not _label(env["device_kind"])
            or any(type(env[x]) is not int or env[x] != 1
                   for x in ("process_count", "device_count"))):
        raise ValueError("Invalid single-device environment")
    key = ScanProfileKey(**raw_key)
    if (key.platform != env["platform"] or key.device_kind != env["device_kind"]
            or key.runtime_id != runtime_identity(env["runtime_id"], versions)
            or key.dtype not in ("float32", "bfloat16") or key.workload != "forward_backward"
            or not all(_positive_int(x) for x in (key.batch, key.length, key.dim, key.state_size))
            or key.batch * key.length * key.dim * key.state_size > 16_777_216):
        raise ValueError("Invalid or incompatible workload")
    budget, chunks, repetitions = (target[k] for k in
                                   ("coefficient_budget", "requested_chunks", "repetitions"))
    if (not _positive_int(budget) or not isinstance(chunks, list)
            or not 1 <= len(chunks) <= 8 or not all(_positive_int(x) for x in chunks)
            or len(set(chunks)) != len(chunks) or type(repetitions) is not int
            or not 3 <= repetitions <= 20):
        raise ValueError("Invalid benchmark protocol or coefficient budget")
    caps = ScanCapabilities(key.platform, key.device_kind, False)
    shape = dict(batch=key.batch, length=key.length, dim=key.dim, state_size=key.state_size,
                 coefficient_budget=budget)
    plans = [plan_scan(caps, **shape, mode="sequential")]
    for chunk in chunks:
        plan = plan_scan(caps, **shape, mode="chunked", chunk_size=chunk)
        if plan not in plans:
            plans.append(plan)
    return key, caps, plans


def validate_report(report):
    """Reconstruct eligible plans and medians; never trust a report's recommendation."""
    if not isinstance(report, dict) or "profile_target" not in report:
        raise ValueError("Missing versioned profile target")
    target = report["profile_target"]
    key, caps, plans = validate_target(target)
    seed = report.get("seed")
    reps = target["repetitions"]
    if (type(seed) is not int or not 0 <= seed <= 2**32 - 1
            or canonical(report.get("key")) != canonical(target["key"])
            or type(report.get("coefficient_budget")) is not int
            or report["coefficient_budget"] != target["coefficient_budget"]
            or "native_evidence" not in report or report["native_evidence"] is not None
            or "peak_memory_bytes" not in report or report["peak_memory_bytes"] is not None
            or report.get("tolerance") != (2e-3 if key.dtype == "bfloat16" else 2e-5)):
        raise ValueError("Incompatible XLA-only report")
    rows = report.get("measurements")
    if not isinstance(rows, list) or len(rows) != len(plans):
        raise ValueError("Incomplete or unexpected candidate grid")
    labels = [f"xla_{p.mode}_{p.chunk_size}" for p in plans]
    orders = [labels[i % len(labels):] + labels[:i % len(labels)] for i in range(reps)]
    if report.get("round_order") != orders:
        raise ValueError("Incomplete or inconsistent round order")
    timings = {}
    for row, plan, label in zip(rows, plans, labels):
        if (not isinstance(row, dict) or row.get("candidate") != label
                or row.get("validated") is not True or "error" in row
                or canonical(row.get("plan")) != canonical(asdict(plan))):
            raise ValueError("Candidate failed validation or does not match planned grid")
        samples = row.get("seconds")
        if (not isinstance(samples, list) or len(samples) != reps
                or not all(_positive_number(x) for x in samples)):
            raise ValueError("Invalid or incomplete samples")
        med = median(samples)
        for field, expected in (("median_seconds", med), ("min_seconds", min(samples)),
                                ("max_seconds", max(samples))):
            value = row.get(field)
            if not _positive_number(value) or value != expected:
                raise ValueError("Timing summary does not match raw samples")
        timings[plan] = med
    if target["schema_version"] == DISTRIBUTED_SCHEMA_VERSION:
        validate_distributed_report(report, target, key)
    return target, seed, timings


def compiler_estimated_data_bytes(record):
    stats = record.get("compiler_memory")
    if not isinstance(stats, dict):
        return None
    values = [stats.get(k) for k in ("argument_size_in_bytes", "output_size_in_bytes",
                                     "temp_size_in_bytes", "alias_size_in_bytes")]
    if any(type(x) is not int or not 0 <= x <= 2**63 - 1 for x in values):
        return None
    args, out, temp, alias = values
    if alias > args + out:
        return None
    estimate = args + out + temp - alias
    claimed = stats.get("estimated_data_bytes")
    return estimate if type(claimed) is int and claimed == estimate <= 2**63 - 1 else None


_TABLES = {SCHEMA_VERSION: "scan_profile_reports_v1",
           DISTRIBUTED_SCHEMA_VERSION: "scan_profile_reports_v2"}


class ScanProfileCatalog:
    """Append-only evidence; may share the existing control-plane SQLite file."""

    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            for table in _TABLES.values():
                db.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                    target TEXT NOT NULL, seed INTEGER NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE, report BLOB NOT NULL,
                    PRIMARY KEY (target, seed))""")

    def import_report(self, raw):
        target, seed, _ = validate_report(read_json(raw))
        encoded = canonical(target)
        table = _TABLES[target["schema_version"]]
        digest = hashlib.sha256(raw).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                f"SELECT sha256, report FROM {table} WHERE target=? AND seed=?",
                (encoded, seed)).fetchone()
            if existing is not None:
                if existing == (digest, raw):
                    return False
                raise ValueError("Conflicting evidence for seed; no overwrite")
            count = db.execute(f"SELECT COUNT(*) FROM {table} WHERE target=?",
                               (encoded,)).fetchone()[0]
            if count >= MAX_SEEDS:
                raise ValueError("Seed limit reached for target")
            db.execute(f"INSERT INTO {table} VALUES (?,?,?,?)",
                       (encoded, seed, digest, raw))
        return True

    def recommend(self, target):
        key, caps, plans = validate_target(target)
        encoded = canonical(target)
        table = _TABLES[target["schema_version"]]
        distributed = target["schema_version"] == DISTRIBUTED_SCHEMA_VERSION
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                f"SELECT seed, sha256, report FROM {table} WHERE target=? ORDER BY seed",
                (encoded,)).fetchall()
        paired, digests, memory, distributed_evidence = {}, [], {}, []
        if len(rows) > MAX_SEEDS:
            raise ValueError("Corrupt catalog: seed limit exceeded")
        for seed, digest, raw in rows:
            if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Corrupt catalog: digest mismatch")
            report = read_json(raw)
            observed, observed_seed, timings = validate_report(report)
            if canonical(observed) != encoded or seed != observed_seed or seed in paired:
                raise ValueError("Corrupt catalog: evidence identity mismatch")
            paired[seed] = timings
            memory[seed] = {plan: compiler_estimated_data_bytes(record)
                            for plan, record in zip(plans, report["measurements"])}
            digests.append(digest)
            if distributed:
                distributed_evidence.append(validate_distributed_report(report, target, key))
        baseline = plans[0]
        measurements, candidates = [], []
        sufficient = len(paired) >= MIN_SEEDS
        if sufficient:
            for plan in plans:
                medians = [r[plan] for r in paired.values()]
                ratios = [r[plan] / r[baseline] for r in paired.values()]
                qualified = plan == baseline or all(r <= .95 for r in ratios)
                estimates = [m[plan] for m in memory.values() if m[plan] is not None]
                memory_range = (dict(min=min(estimates), max=max(estimates))
                                if len(estimates) == len(paired) else None)
                candidates.append(dict(plan=asdict(plan), median_seed_seconds=median(medians),
                                       worst_seed_ratio=max(ratios), eligible=qualified,
                                       compiler_estimated_data_bytes=memory_range,
                                       compiler_memory_seed_count=len(estimates)))
                if qualified:
                    measurements.append(ScanMeasurement(key, plan, median(medians),
                                                        len(paired) * target["repetitions"], True))
        selected = select_profiled_scan(caps, key, coefficient_budget=target["coefficient_budget"],
                                        measurements=measurements)
        reason = ("insufficient_seeds" if not sufficient else
                  "consistent_improvement" if selected != baseline else "no_consistent_improvement")
        result = dict(schema_version=target["schema_version"], target=target, selected=asdict(selected),
                      reason=reason, seeds=list(paired), evidence_sha256=digests,
                      candidates=candidates, scope="offline XLA recommendation only")
        if distributed:
            result["scope"] = "offline single-process multi-device XLA recommendation only"
            result["distributed"] = summarize_distributed(target, distributed_evidence) if sufficient else None
        return result

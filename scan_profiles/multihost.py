"""Experimental coordinated scan diagnostics, deliberately outside profile selection.

All ranks are required. Digests detect corruption/mixing of trusted local evidence;
they are not hardware attestation or signatures.
"""
import hashlib
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict
from statistics import median

from scan_profiles.catalog import (
    MAX_REPORT_BYTES, _exact, _positive_number, _validate_single_target, canonical, read_json,
)
from scan_profiles.distributed import KINDS, MAX_GLOBAL_WORK

PROTOCOL = "scan_multihost_preflight_v1"
MAX_RANK_BYTES = 48 * 1024
MAX_PROCESSES = 4
MAX_LOCAL_DEVICES = 4


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_target(target):
    return validate_coordinated_target(target, protocol=PROTOCOL, min_processes=2,
                                       max_processes=MAX_PROCESSES, max_local_devices=MAX_LOCAL_DEVICES)


def validate_coordinated_target(target, *, protocol, min_processes, max_processes, max_local_devices):
    """Shared topology checks; callers retain distinct versioned protocol bounds."""
    _exact(target, ("protocol", "key", "environment", "topology",
                    "coefficient_budget", "requested_chunks", "repetitions"))
    env, topology = target["environment"], target["topology"]
    _exact(env, ("revision", "runtime_id", "versions", "platform", "device_kind",
                 "process_count", "device_count"))
    _exact(topology, ("scheme", "execution_class", "axis", "local_device_count", "devices",
                      "global_batch"))
    count, local = env["process_count"], topology["local_device_count"]
    if (target["protocol"] != protocol or type(count) is not int or not min_processes <= count <= max_processes
            or type(local) is not int or not 1 <= local <= max_local_devices
            or type(env["device_count"]) is not int or env["device_count"] != count * local
            or env["platform"] not in tuple(KINDS) or topology["execution_class"] != KINDS[env["platform"]]
            or topology["scheme"] != "pmap_shared_a_fp32" or topology["axis"] != "data"):
        raise ValueError("Invalid coordinated topology")
    projection = {k: v for k, v in target.items() if k not in ("topology", "protocol")}
    projection["schema_version"] = 1
    projection["environment"] = {**env, "process_count": 1, "device_count": 1}
    key, _, plans = _validate_single_target(projection)
    total = count * local
    if (type(topology["global_batch"]) is not int or topology["global_batch"] != key.batch * total
            or total * key.batch * key.length * key.dim * key.state_size > MAX_GLOBAL_WORK
            or max(p.coefficient_bytes for p in plans) * total > target["coefficient_budget"]):
        raise ValueError("Global reference or candidate work exceeds pilot budget")
    devices = topology["devices"]
    if not isinstance(devices, list) or len(devices) != total:
        raise ValueError("Incomplete global device inventory")
    ids = set()
    for i, dev in enumerate(devices):
        _exact(dev, ("id", "process_index", "device_kind", "coords", "core_on_chip"))
        if (type(dev["id"]) is not int or not 0 <= dev["id"] < 2**31 or dev["id"] in ids
                or type(dev["process_index"]) is not int or dev["process_index"] != i // local
                or dev["device_kind"] != env["device_kind"]):
            raise ValueError("Invalid rank-major device order or heterogeneous devices")
        ids.add(dev["id"])
        coords, core = dev["coords"], dev["core_on_chip"]
        if coords is not None and (not isinstance(coords, list) or not 1 <= len(coords) <= 8
                                   or any(type(v) is not int or not 0 <= v < 2**31 for v in coords)):
            raise ValueError("Invalid coordinates")
        if core is not None and (type(core) is not int or not 0 <= core < 2**31):
            raise ValueError("Invalid core identity")
    return key, plans


def campaign_identity(target, campaign, seed):
    if (not isinstance(campaign, str) or not re.fullmatch(r"[a-f0-9]{32}", campaign)
            or type(seed) is not int or not 0 <= seed <= 2**32 - 1):
        raise ValueError("Invalid campaign identity or seed")
    return digest(canonical({"target": target, "campaign": campaign, "seed": seed}).encode())


def labels_and_orders(plans, repetitions):
    labels = [f"xla_{p.mode}_{p.chunk_size}" for p in plans]
    return labels, [labels[i % len(labels):] + labels[:i % len(labels)] for i in range(repetitions)]


def validate_rank(raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_RANK_BYTES:
        raise ValueError("Rank evidence exceeds size limit")
    report = read_json(raw)
    _exact(report, ("target", "campaign", "seed", "rank", "local_device_ids", "consensus",
                    "round_order", "measurements"))
    target = report["target"]
    _, plans = validate_target(target)
    env, topology = target["environment"], target["topology"]
    rank, local = report["rank"], topology["local_device_count"]
    if type(rank) is not int or not 0 <= rank < env["process_count"]:
        raise ValueError("Invalid rank")
    offset, total = rank * local, env["device_count"]
    expected_ids = [d["id"] for d in topology["devices"][offset:offset + local]]
    if canonical(report["local_device_ids"]) != canonical(expected_ids):
        raise ValueError("Local device inventory mismatch")
    consensus = report["consensus"]
    _exact(consensus, ("sha256", "axis_indices", "axis_sums"))
    if (consensus["sha256"] != campaign_identity(target, report["campaign"], report["seed"])
            or canonical(consensus["axis_indices"]) != canonical(list(range(offset, offset + local)))
            or canonical(consensus["axis_sums"]) != canonical([total * (total + 1) // 2] * local)):
        raise ValueError("Invalid global consensus or collective witness")
    labels, orders = labels_and_orders(plans, target["repetitions"])
    rows = report["measurements"]
    if report["round_order"] != orders or not isinstance(rows, list) or len(rows) != len(plans):
        raise ValueError("Incomplete candidate campaign")
    for row, plan, label in zip(rows, plans, labels):
        _exact(row, ("candidate", "plan", "forward_oracle", "six_gradients", "shared_a_reduced",
                     "seconds"))
        if (row["candidate"] != label or canonical(row["plan"]) != canonical(asdict(plan))
                or any(row[k] is not True for k in ("forward_oracle", "six_gradients", "shared_a_reduced"))
                or not isinstance(row["seconds"], list) or len(row["seconds"]) != target["repetitions"]
                or not all(_positive_number(v) and v >= 1e-12 for v in row["seconds"])):
            raise ValueError("Rank candidate parity or samples invalid")
    return report


def assemble(raw_ranks):
    """Reconstruct complete evidence from raw rank bytes; never average rank medians."""
    if not isinstance(raw_ranks, (list, tuple)) or not 2 <= len(raw_ranks) <= MAX_PROCESSES:
        raise ValueError("Missing or excessive rank reports")
    reports = [(validate_rank(raw), raw) for raw in raw_ranks]
    reports.sort(key=lambda pair: pair[0]["rank"])
    first = reports[0][0]
    target, campaign, seed = first["target"], first["campaign"], first["seed"]
    if ([r["rank"] for r, _ in reports] != list(range(target["environment"]["process_count"]))
            or any(canonical(r["target"]) != canonical(target) or r["campaign"] != campaign
                   or r["seed"] != seed for r, _ in reports)):
        raise ValueError("Incomplete, duplicate or mixed campaign")
    measurements = []
    for i, row in enumerate(first["measurements"]):
        samples = [max(values) for values in zip(*(r["measurements"][i]["seconds"] for r, _ in reports))]
        measurements.append(dict(candidate=row["candidate"], max_rank_seconds=samples,
                                 median_max_rank_seconds=median(samples)))
    result = dict(protocol=PROTOCOL, target=target, campaign=campaign, seed=seed,
                  evidence=[dict(sha256=digest(raw), raw=raw.decode("utf-8")) for _, raw in reports],
                  measurements=measurements, physical_peak_memory_bytes=None,
                  recommendation=None, scope="diagnostic_only_not_hardware_attestation")
    if len(canonical(result).encode()) > MAX_REPORT_BYTES:
        raise ValueError("Aggregate evidence exceeds size limit")
    return result


def validate_aggregate(raw):
    report = read_json(raw)
    if not isinstance(report, dict) or not isinstance(report.get("evidence"), list):
        raise ValueError("Missing rank evidence")
    if not 2 <= len(report["evidence"]) <= MAX_PROCESSES:
        raise ValueError("Invalid rank evidence count")
    ranks = []
    for item in report["evidence"]:
        _exact(item, ("sha256", "raw"))
        if not isinstance(item["raw"], str):
            raise ValueError("Invalid raw evidence")
        try:
            encoded = item["raw"].encode("utf-8")
        except UnicodeError as exc:
            raise ValueError("Invalid rank encoding") from exc
        if digest(encoded) != item["sha256"]:
            raise ValueError("Rank digest mismatch")
        ranks.append(encoded)
    if canonical(assemble(ranks)) != canonical(report):
        raise ValueError("Aggregate does not match reconstructed rank evidence")
    return report


class MultiHostEvidenceCatalog:
    """Diagnostic-only table in the existing SQLite database; no profile promotion."""
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS scan_multihost_evidence_v1 (
                campaign TEXT PRIMARY KEY, target TEXT NOT NULL, seed INTEGER NOT NULL,
                sha256 TEXT NOT NULL UNIQUE, report BLOB NOT NULL)""")

    def import_report(self, raw):
        report = validate_aggregate(raw)
        row = (report["campaign"], canonical(report["target"]), report["seed"], digest(raw), raw)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM scan_multihost_evidence_v1 WHERE campaign=?",
                                  (row[0],)).fetchone()
            if existing is not None:
                if existing == row:
                    return False
                raise ValueError("Conflicting campaign evidence; no overwrite")
            db.execute("INSERT INTO scan_multihost_evidence_v1 VALUES (?,?,?,?,?)", row)
        return True

    def get(self, campaign):
        if not isinstance(campaign, str) or not re.fullmatch(r"[a-f0-9]{32}", campaign):
            raise ValueError("Invalid campaign identity")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT target, seed, sha256, report FROM scan_multihost_evidence_v1 WHERE campaign=?",
                             (campaign,)).fetchone()
        if row is None:
            return None
        target, seed, expected, raw = row
        if digest(raw) != expected:
            raise ValueError("Stored evidence digest mismatch")
        report = validate_aggregate(raw)
        if (report["campaign"], canonical(report["target"]), report["seed"]) != (campaign, target, seed):
            raise ValueError("Stored evidence identity mismatch")
        return report

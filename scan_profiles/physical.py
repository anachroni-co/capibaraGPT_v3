"""Phase 9: bounded, isolated three-seed XLA campaigns, never runtime activation.

All evidence is from trusted, reviewed local workers; not signed or attested.
The allocator high-water mark is not total physical HBM usage.
"""
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict
from statistics import median

from scan_profiles.catalog import (
    _exact, _invalid_constant, _label, _positive_number, _unique_pairs, canonical, read_json,
)
from scan_profiles.multihost import digest, validate_coordinated_target
from scan_profiles.policy import ScanCapabilities, plan_scan

PROTOCOL = "scan_physical_candidate_v1"
SEEDS = (0, 1, 2)
SLOTS = ((0, 0), (0, 1), (1, 1), (1, 0), (2, 0), (2, 1))
MAX_RANK_BYTES = 48 * 1024
MAX_BUNDLE_BYTES = 3 * 1024 * 1024
MAX_WORK = 1_048_576
PROVIDERS = {"mn5_h100": "gpu", "tpu_v5e": "tpu", "ci_cpu": "cpu"}
MEMORY_SCOPE = "fresh_process_allocator_high_water_before_reference_not_physical_hbm"


def _hex(value, size):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{%d}" % size, value) is not None


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _topology(provider, ranks, local):
    if not _integer(ranks, 1, 8) or not _integer(local, 1, 8):
        raise ValueError("Invalid physical campaign topology")
    if (provider == "mn5_h100" and 1 <= ranks <= 4 and local == 4
            or provider == "tpu_v5e" and ((ranks == 1 and local in (1, 4, 8))
                                           or (ranks in (2, 4, 8) and local == 8))
            or provider == "ci_cpu" and ranks == 2 and local == 1):
        return
    raise ValueError("Unsupported provider topology; no partial slice remapping")


def validate_manifest(m):
    _exact(m, ("protocol", "campaign", "revision", "provider", "runtime_id", "allocation_label",
               "process_count", "local_devices", "batch", "length", "dim", "state_size", "dtype",
               "chunk", "coefficient_budget", "repetitions", "wall_minutes", "max_device_minutes"))
    provider = m["provider"]
    if (m["protocol"] != PROTOCOL or not _hex(m["campaign"], 32) or not _hex(m["revision"], 40)
            or not isinstance(provider, str) or provider not in PROVIDERS
            or not _label(m["runtime_id"]) or not _label(m["allocation_label"])):
        raise ValueError("Invalid campaign identity")
    ranks, local = m["process_count"], m["local_devices"]
    _topology(provider, ranks, local)
    if (not all(_integer(m[k], 1, MAX_WORK) for k in ("batch", "length", "dim", "state_size", "chunk"))
            or m["dtype"] not in ("float32", "bfloat16")
            or not _integer(m["coefficient_budget"], 1, 64 * 1024 * 1024)
            or not _integer(m["repetitions"], 3, 5)
            or not _integer(m["wall_minutes"], 1, 30)
            or not _integer(m["max_device_minutes"], 1, 100000)):
        raise ValueError("Invalid bounded campaign workload or budget")
    total = ranks * local
    if (total * m["batch"] * m["length"] * m["dim"] * m["state_size"] > MAX_WORK
            or not 1 < m["chunk"] < m["length"]
            or len(SLOTS) * total * m["wall_minutes"] > m["max_device_minutes"]):
        raise ValueError("Work, distinct candidate or planned device-minute budget exceeded")
    caps = ScanCapabilities(PROVIDERS[provider], "planned", False)
    shape = dict(batch=m["batch"], length=m["length"], dim=m["dim"], state_size=m["state_size"],
                 coefficient_budget=m["coefficient_budget"])
    plans = [plan_scan(caps, **shape, mode="sequential"),
             plan_scan(caps, **shape, mode="chunked", chunk_size=m["chunk"])]
    if plans[1].chunk_size != m["chunk"] or max(p.coefficient_bytes for p in plans) * total > m["coefficient_budget"]:
        raise ValueError("Global coefficient budget or requested candidate not reproducible")
    return plans


def validate_target(target):
    return validate_coordinated_target(target, protocol=PROTOCOL, min_processes=1,
                                       max_processes=8, max_local_devices=8)


def match_target(m, target):
    plans = validate_manifest(m)
    key, actual = validate_target(target)
    env, topology = target["environment"], target["topology"]
    provider, kind = m["provider"], env["device_kind"]
    if (actual != plans or env["platform"] != PROVIDERS[provider] or env["revision"] != m["revision"]
            or env["runtime_id"] != m["runtime_id"] or env["process_count"] != m["process_count"]
            or topology["local_device_count"] != m["local_devices"]
            or target["coefficient_budget"] != m["coefficient_budget"] or target["repetitions"] != m["repetitions"]
            or target["requested_chunks"] != [m["chunk"]]
            or any(getattr(key, k) != m[k] for k in ("batch", "length", "dim", "state_size", "dtype"))):
        raise ValueError("Observed target differs from planned campaign")
    if provider == "mn5_h100" and not re.search(r"\bH100\b", kind, re.IGNORECASE):
        raise ValueError("GPU is not observed as H100")
    if provider == "tpu_v5e":
        if not re.fullmatch(r"TPU v5 (lite|e)|TPU v5e", kind, re.IGNORECASE):
            raise ValueError("TPU is not observed as v5e")
        coords = [d["coords"] for d in topology["devices"]]
        if any(c is None for c in coords) or len({tuple(c) for c in coords}) != len(coords):
            raise ValueError("Missing or repeated TPU physical coordinate identity")
    return key, plans


def manifest_sha(m):
    return digest(canonical(m).encode())


def consensus_sha(m, target, slot):
    return digest(canonical(dict(manifest_sha256=manifest_sha(m), target=target, slot=slot)).encode())


def _validate_runtime(runtime, provider):
    _exact(runtime, ("backend_version", "python", "numpy", "flags_sha256", "driver_version",
                     "libtpu_sha256", "host_sha256", "allocation_sha256"))
    for field in ("backend_version", "python", "numpy", "driver_version"):
        if runtime[field] is not None and not _label(runtime[field]):
            raise ValueError("Invalid observed runtime field")
    for field in ("libtpu_sha256", "allocation_sha256"):
        if runtime[field] is not None and not _hex(runtime[field], 64):
            raise ValueError("Invalid optional runtime digest")
    if not _hex(runtime["flags_sha256"], 64) or not _hex(runtime["host_sha256"], 64):
        raise ValueError("Missing observed configuration or host digest")
    if provider == "ci_cpu" and (runtime["driver_version"] is not None or runtime["libtpu_sha256"] is not None):
        raise ValueError("CPU diagnostic cannot contain accelerator identity")


def _memory_snapshot(rows, ids):
    if not isinstance(rows, list) or len(rows) != len(ids):
        raise ValueError("Incomplete allocator inventory")
    for row, i in zip(rows, ids):
        _exact(row, ("device_id", "stats"))
        if type(row["device_id"]) is not int or row["device_id"] != i:
            raise ValueError("Allocator device mismatch")
        if row["stats"] is not None:
            stats = row["stats"]
            if (not isinstance(stats, dict) or not stats
                    or set(stats) - {"bytes_in_use", "peak_bytes_in_use", "bytes_limit", "pool_bytes", "peak_pool_bytes"}
                    or not all(_integer(v, 0, 2**63 - 1) for v in stats.values())):
                raise ValueError("Invalid allocator counter")
            if ("bytes_in_use" in stats and "peak_bytes_in_use" in stats
                    and stats["bytes_in_use"] > stats["peak_bytes_in_use"]):
                raise ValueError("Allocator live bytes exceed observed high-water mark")


def validate_rank(m, raw):
    if not isinstance(raw, bytes) or len(raw) > MAX_RANK_BYTES:
        raise ValueError("Rank evidence too large")
    r = read_json(raw)
    _exact(r, ("manifest_sha256", "slot", "seed", "candidate", "rank", "process_nonce", "target",
               "runtime", "consensus", "local_device_ids", "seconds", "elapsed_seconds", "parity",
               "allocator_before", "allocator_after", "memory_scope"))
    key, plans = match_target(m, r["target"])
    slot, rank = r["slot"], r["rank"]
    if (r["manifest_sha256"] != manifest_sha(m) or not _integer(slot, 0, len(SLOTS) - 1)
            or not _integer(rank, 0, m["process_count"] - 1) or not _hex(r["process_nonce"], 32)):
        raise ValueError("Invalid rank or campaign identity")
    seed, index = SLOTS[slot]
    if type(r["seed"]) is not int or r["seed"] != seed or canonical(r["candidate"]) != canonical(asdict(plans[index])):
        raise ValueError("Wrong isolation slot or candidate")
    _validate_runtime(r["runtime"], m["provider"])
    local, total = m["local_devices"], m["local_devices"] * m["process_count"]
    offset = rank * local
    ids = [d["id"] for d in r["target"]["topology"]["devices"][offset:offset + local]]
    if canonical(r["local_device_ids"]) != canonical(ids):
        raise ValueError("Local inventory mismatch")
    expected = dict(sha256=consensus_sha(m, r["target"], slot), axis_indices=list(range(offset, offset + local)),
                    axis_sums=[total * (total + 1) // 2] * local)
    if canonical(r["consensus"]) != canonical(expected):
        raise ValueError("Invalid collective witness")
    parity = r["parity"]
    _exact(parity, ("forward_state_numpy", "six_gradients", "shared_a_fp32", "checked_samples", "tolerance"))
    if (any(parity[k] is not True for k in ("forward_state_numpy", "six_gradients", "shared_a_fp32"))
            or not _integer(parity["checked_samples"], m["repetitions"] + 1, m["repetitions"] + 1)
            or parity["tolerance"] != (2e-3 if key.dtype == "bfloat16" else 2e-5)):
        raise ValueError("Incomplete numerical parity")
    if (not isinstance(r["seconds"], list) or len(r["seconds"]) != m["repetitions"]
            or not all(_positive_number(x) and x >= 1e-12 for x in r["seconds"])
            or not _positive_number(r["elapsed_seconds"]) or r["elapsed_seconds"] > m["wall_minutes"] * 60
            or sum(r["seconds"]) > r["elapsed_seconds"] or r["memory_scope"] != MEMORY_SCOPE):
        raise ValueError("Invalid timing, deadline or memory scope")
    _memory_snapshot(r["allocator_before"], ids)
    _memory_snapshot(r["allocator_after"], ids)
    for before, after in zip(r["allocator_before"], r["allocator_after"]):
        a, b = before["stats"] or {}, after["stats"] or {}
        if ("peak_bytes_in_use" in a and "peak_bytes_in_use" in b
                and b["peak_bytes_in_use"] < a["peak_bytes_in_use"]):
            raise ValueError("Allocator high-water counter decreased")
    return r


def _peak(r):
    values = []
    for before, after in zip(r["allocator_before"], r["allocator_after"]):
        a, b = before["stats"] or {}, after["stats"] or {}
        # A peak dominated by runtime startup cannot identify candidate usage.
        if ("peak_bytes_in_use" not in a or "peak_bytes_in_use" not in b
                or b["peak_bytes_in_use"] <= a["peak_bytes_in_use"]
                or "bytes_in_use" not in b):
            return None
        values.append(b["peak_bytes_in_use"])
    return values


def assemble(m, raws):
    plans = validate_manifest(m)
    expected_count = len(SLOTS) * m["process_count"]
    if not isinstance(raws, (list, tuple)) or len(raws) != expected_count:
        raise ValueError("All six isolated groups and ranks are required")
    evidence = sorted([(validate_rank(m, raw), raw) for raw in raws],
                      key=lambda pair: (pair[0]["slot"], pair[0]["rank"]))
    reports = [r for r, _ in evidence]
    if ([(r["slot"], r["rank"]) for r in reports] != [(s, k) for s in range(len(SLOTS)) for k in range(m["process_count"])]
            or len({r["process_nonce"] for r in reports}) != expected_count
            or any(canonical(r["target"]) != canonical(reports[0]["target"]) for r in reports)):
        raise ValueError("Duplicate, mixed, non-isolated or inconsistent campaign")
    rank_runtime = [r["runtime"] for r in reports[:m["process_count"]]]
    if any(canonical(r["runtime"]) != canonical(rank_runtime[r["rank"]]) for r in reports):
        raise ValueError("Runtime identity changed between isolated candidates")
    # Common compiler environment on every rank, host digest excepted.
    common = [{k: v for k, v in r.items() if k != "host_sha256"} for r in rank_runtime]
    if any(canonical(r) != canonical(common[0]) for r in common):
        raise ValueError("Heterogeneous compiler/allocator/allocation identity")
    provider = m["provider"]
    blockers = []
    if provider == "ci_cpu":
        blockers.append("cpu_simulation_not_physical")
    elif len({r["host_sha256"] for r in rank_runtime}) != m["process_count"]:
        blockers.append("distinct_host_identity_missing")
    runtime = common[0]
    if (not runtime["backend_version"] or not runtime["python"] or not runtime["numpy"]
            or (provider != "ci_cpu" and not runtime["allocation_sha256"])
            or (provider == "mn5_h100" and not runtime["driver_version"])
            or (provider == "tpu_v5e" and (not runtime["libtpu_sha256"]
                                           or not reports[0]["target"]["environment"]["versions"]["libtpu"]))):
        blockers.append("incomplete_runtime_identity")
    pairs = {}
    for slot, (seed, candidate) in enumerate(SLOTS):
        rows = [r for r in reports if r["slot"] == slot]
        seconds = [max(v) for v in zip(*(r["seconds"] for r in rows))]
        peaks = [_peak(r) for r in rows]
        peaks = [v for group in peaks for v in group] if all(p is not None for p in peaks) else None
        pairs[(seed, candidate)] = (seconds, peaks)
    summaries = []
    tokens = reports[0]["target"]["topology"]["global_batch"] * m["length"]
    for seed in SEEDS:
        baseline, bm = pairs[(seed, 0)]
        candidate, cm = pairs[(seed, 1)]
        b, c = median(baseline), median(candidate)
        ratio = c / b
        memory_ok = bm is not None and cm is not None and all(x <= y for x, y in zip(cm, bm))
        if bm is None or cm is None:
            blockers.append("isolated_allocator_peak_unavailable")
        elif not memory_ok:
            blockers.append("allocator_high_water_regression")
        if ratio > .95:
            blockers.append("paired_latency_improvement_below_5_percent")
        summaries.append(dict(seed=seed, baseline_seconds=b, candidate_seconds=c, latency_ratio=ratio,
                              baseline_tokens_per_second=tokens / b, candidate_tokens_per_second=tokens / c,
                              baseline_allocator_peak_bytes=bm, candidate_allocator_peak_bytes=cm,
                              allocator_non_regression=memory_ok))
    blockers = sorted(set(blockers))
    result = dict(protocol=PROTOCOL, manifest=m, target=reports[0]["target"], paired_seeds=summaries,
                  candidate=asdict(plans[1]), blockers=blockers,
                  status="blocked" if blockers else "eligible_for_manual_model_validation",
                  physical_peak_memory_bytes=None, recommendation=None, runtime_modified=False,
                  evidence=[dict(sha256=digest(raw), raw=raw.decode("utf-8")) for _, raw in evidence])
    if len(canonical(result).encode()) > MAX_BUNDLE_BYTES:
        raise ValueError("Evidence bundle exceeds bounded size")
    return result


def validate_bundle(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_BUNDLE_BYTES:
        raise ValueError("Invalid physical evidence size")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
        canonical(value)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid physical evidence JSON") from exc
    if not isinstance(value, dict) or not isinstance(value.get("evidence"), list):
        raise ValueError("Incomplete evidence")
    m = value.get("manifest")
    validate_manifest(m)
    if len(value["evidence"]) != len(SLOTS) * m["process_count"]:
        raise ValueError("Wrong evidence count")
    ranks = []
    for item in value["evidence"]:
        _exact(item, ("sha256", "raw"))
        if not isinstance(item["raw"], str):
            raise ValueError("Invalid raw receipt")
        encoded = item["raw"].encode("utf-8")
        if digest(encoded) != item["sha256"]:
            raise ValueError("Rank digest mismatch")
        ranks.append(encoded)
    if canonical(assemble(m, ranks)) != canonical(value):
        raise ValueError("Bundle differs from reconstructed decision")
    return value


class PhysicalCampaignCatalog:
    """Immutable offline evidence, separate from active profile/attempt storage."""
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS scan_physical_campaigns_v1 (
                campaign TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, bundle BLOB NOT NULL)""")

    def import_bundle(self, raw):
        value = validate_bundle(raw)
        row = (value["manifest"]["campaign"], digest(raw), raw)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT campaign,sha256,bundle FROM scan_physical_campaigns_v1 WHERE campaign=?",
                                  (row[0],)).fetchone()
            if existing is not None:
                if existing == row:
                    return False
                raise ValueError("Campaign conflict; no overwrite")
            db.execute("INSERT INTO scan_physical_campaigns_v1 VALUES (?,?,?)", row)
        return True

    def get(self, campaign):
        if not _hex(campaign, 32):
            raise ValueError("Invalid campaign")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT sha256,bundle FROM scan_physical_campaigns_v1 WHERE campaign=?",
                             (campaign,)).fetchone()
        if row is None:
            return None
        expected, raw = row
        if digest(raw) != expected:
            raise ValueError("Stored bundle digest mismatch")
        value = validate_bundle(raw)
        if value["manifest"]["campaign"] != campaign:
            raise ValueError("Stored campaign mismatch")
        return value


def compare_scaling(small_raw, large_raw):
    """Fixed global work between separately executed physical campaigns.

    Diagnostic comparison only, not a pure interconnect or production claim.
    """
    small, large = validate_bundle(small_raw), validate_bundle(large_raw)
    a, b = small["manifest"], large["manifest"]
    x, y = small["target"], large["target"]
    if (a["provider"] == "ci_cpu" or a["provider"] != b["provider"]
            or a["campaign"] == b["campaign"]
            or x["environment"]["device_count"] >= y["environment"]["device_count"]
            or x["topology"]["global_batch"] != y["topology"]["global_batch"]
            or any(a[k] != b[k] for k in ("revision", "runtime_id", "length", "dim", "state_size",
                                          "dtype", "chunk", "repetitions", "coefficient_budget"))
            or any(x["environment"][k] != y["environment"][k]
                   for k in ("versions", "platform", "device_kind"))
            or any(set(report["blockers"]) & {"distinct_host_identity_missing", "incomplete_runtime_identity"}
                   for report in (small, large))):
        raise ValueError("Scaling requires two comparable physical campaigns with fixed global work")
    def common(report):
        runtime = read_json(report["evidence"][0]["raw"].encode())["runtime"]
        return {k: v for k, v in runtime.items() if k not in ("allocation_sha256", "host_sha256")}
    if canonical(common(small)) != canonical(common(large)):
        raise ValueError("Scaling compiler/driver/configuration mismatch")
    factor = y["environment"]["device_count"] / x["environment"]["device_count"]
    seeds = []
    for first, second in zip(small["paired_seeds"], large["paired_seeds"]):
        base = first["baseline_seconds"] / second["baseline_seconds"]
        candidate = first["candidate_seconds"] / second["candidate_seconds"]
        seeds.append(dict(seed=first["seed"], baseline_speedup=base, candidate_speedup=candidate,
                          baseline_efficiency=base / factor, candidate_efficiency=candidate / factor))
    return dict(scope="fixed_global_work_separate_physical_campaigns_diagnostic_only",
                small_campaign=a["campaign"], large_campaign=b["campaign"],
                small_devices=x["environment"]["device_count"], large_devices=y["environment"]["device_count"],
                global_batch=x["topology"]["global_batch"], paired_seeds=seeds,
                baseline_median_speedup=median([r["baseline_speedup"] for r in seeds]),
                candidate_median_speedup=median([r["candidate_speedup"] for r in seeds]),
                recommendation=None)

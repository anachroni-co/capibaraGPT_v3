"""Version 2: bounded single-process, multi-device XLA evidence contract.

No JAX dependency. A topology identity is not proof of hardware attestation.
"""
from statistics import median

DISTRIBUTED_SCHEMA_VERSION = 2
MAX_DEVICES = 8
MAX_GLOBAL_WORK = 4_194_304
SCHEME = "pmap_data_parallel_shared_a_fp32"
KINDS = {"cpu": "cpu_simulated", "gpu": "gpu_hardware", "tpu": "tpu_hardware"}


def validate_distributed_target(target):
    from scan_profiles.catalog import _exact, _validate_single_target
    _exact(target, ("schema_version", "key", "environment", "coefficient_budget",
                    "requested_chunks", "repetitions", "topology"))
    if type(target["schema_version"]) is not int or target["schema_version"] != DISTRIBUTED_SCHEMA_VERSION:
        raise ValueError("Unsupported distributed schema")
    env, topology = target["environment"], target["topology"]
    _exact(env, ("revision", "runtime_id", "versions", "platform", "device_kind",
                 "process_count", "device_count"))
    _exact(topology, ("scheme", "execution_class", "axis", "local_device_count", "global_device_count",
                      "devices", "global_batch"))
    count = env["device_count"]
    if (type(count) is not int or not 2 <= count <= MAX_DEVICES
            or type(env["process_count"]) is not int or env["process_count"] != 1
            or topology["scheme"] != SCHEME or topology["axis"] != "data"
            or env["platform"] not in tuple(KINDS) or topology["execution_class"] != KINDS[env["platform"]]
            or any(type(topology[k]) is not int or topology[k] != count
                   for k in ("local_device_count", "global_device_count"))):
        raise ValueError("Requires one process and an identical bounded data-parallel topology")
    projection = {k: v for k, v in target.items() if k != "topology"}
    projection["schema_version"] = 1
    projection["environment"] = {**env, "device_count": 1}
    key, caps, plans = _validate_single_target(projection)
    if (type(topology["global_batch"]) is not int or topology["global_batch"] != count * key.batch
            or count * key.batch * key.length * key.dim * key.state_size > MAX_GLOBAL_WORK
            or plans[0].coefficient_bytes * count > target["coefficient_budget"]):
        raise ValueError("Global work or single-device scaling reference exceeds pilot budget")
    devices = topology["devices"]
    if not isinstance(devices, list) or len(devices) != count:
        raise ValueError("Incomplete ordered device identity")
    ids = set()
    for dev in devices:
        _exact(dev, ("id", "process_index", "device_kind", "coords", "core_on_chip"))
        if (type(dev["id"]) is not int or not 0 <= dev["id"] < 2**31
                or dev["id"] in ids or type(dev["process_index"]) is not int or dev["process_index"] != 0
                or dev["device_kind"] != env["device_kind"]):
            raise ValueError("Invalid or heterogeneous device order")
        ids.add(dev["id"])
        coords, core = dev["coords"], dev["core_on_chip"]
        if coords is not None and (not isinstance(coords, list) or not 1 <= len(coords) <= 8
                                   or any(type(v) is not int or not 0 <= v < 2**31 for v in coords)):
            raise ValueError("Invalid device coordinates")
        if core is not None and (type(core) is not int or not 0 <= core < 2**31):
            raise ValueError("Invalid core identity")
    return key, caps, plans


def paired_order(first, second, repetitions):
    return [[first, second] if i % 2 == 0 else [second, first] for i in range(repetitions)]


def _validate_pair(value, first, second, repetitions):
    from scan_profiles.catalog import _exact, _positive_number
    _exact(value, ("validated", "series", "round_order"))
    if value["validated"] is not True or value["round_order"] != paired_order(first, second, repetitions):
        raise ValueError("Unvalidated or incomplete paired campaign")
    _exact(value["series"], (first, second))
    medians = {}
    for kind in (first, second):
        row = value["series"][kind]
        _exact(row, ("seconds", "median_seconds"))
        samples = row["seconds"]
        if (not isinstance(samples, list) or len(samples) != repetitions
                or not all(_positive_number(x) and x >= 1e-12 for x in samples)
                or not _positive_number(row["median_seconds"])
                or row["median_seconds"] != median(samples)):
            raise ValueError("Invalid paired timing evidence")
        medians[kind] = row["median_seconds"]
    return medians


def validate_distributed_report(report, target, key):
    """No reliance on a report's claimed speedup, memory peak or selected plan."""
    from scan_profiles.catalog import _exact
    count, reps = target["topology"]["global_device_count"], target["repetitions"]
    collective, scaling = report.get("collective"), report.get("scaling")
    _exact(collective, ("logical_payload_bytes_per_device", "pair"))
    payload = collective["logical_payload_bytes_per_device"]
    if type(payload) is not int or payload != key.dim * key.state_size * 4:
        raise ValueError("Incompatible FP32 shared-gradient payload")
    communication = _validate_pair(collective["pair"], "pmean", "local_control", reps)
    _exact(scaling, ("global_batch", "reference_device_id", "pair"))
    if (type(scaling["global_batch"]) is not int or scaling["global_batch"] != key.batch * count
            or type(scaling["reference_device_id"]) is not int
            or scaling["reference_device_id"] != target["topology"]["devices"][0]["id"]):
        raise ValueError("Scaling reference does not match fixed global workload")
    reference = _validate_pair(scaling["pair"], "single_device_vmap", "multi_device_pmap", reps)
    if any(x < 1e-12 for row in report["measurements"] for x in row["seconds"]):
        raise ValueError("Unphysical timing resolution")
    # Allocator snapshots are optional for each actual device; never kernel peaks.
    for field in ("allocator_before", "allocator_after"):
        rows = report.get(field)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("Incomplete ordered allocator inventory")
        for dev, row in zip(target["topology"]["devices"], rows):
            _exact(row, ("device_id", "stats"))
            if type(row["device_id"]) is not int or row["device_id"] != dev["id"]:
                raise ValueError("Allocator snapshot device mismatch")
            stats = row["stats"]
            if stats is not None and (not isinstance(stats, dict) or not stats
                    or set(stats) - {"bytes_in_use", "peak_bytes_in_use", "bytes_limit", "pool_bytes", "peak_pool_bytes"}
                    or any(type(v) is not int or not 0 <= v <= 2**63 - 1 for v in stats.values())):
                raise ValueError("Invalid optional allocator counters")
    return communication, reference


def summarize_distributed(target, reports):
    """Median of paired seed medians; no network bandwidth or physical peak claim."""
    if not reports:
        return None
    count = target["topology"]["global_device_count"]
    communication, reference = zip(*reports)
    speedups = [r["single_device_vmap"] / r["multi_device_pmap"] for r in reference]
    return dict(device_count=count, global_batch=target["topology"]["global_batch"],
                execution_class=target["topology"]["execution_class"],
                logical_payload_bytes_per_device=target["key"]["dim"] * target["key"]["state_size"] * 4,
                collective_median_seed_seconds=median([r["pmean"] for r in communication]),
                local_control_median_seed_seconds=median([r["local_control"] for r in communication]),
                single_device_median_seed_seconds=median([r["single_device_vmap"] for r in reference]),
                multi_device_median_seed_seconds=median([r["multi_device_pmap"] for r in reference]),
                median_paired_speedup=median(speedups), median_paired_efficiency=median(speedups) / count,
                physical_peak_memory_bytes=None,
                scope="fixed-workload synthetic scan; no model training or link traffic claim")

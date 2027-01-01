"""Bounded opt-in XLA/Pallas scan pilot; never activates Pallas dispatch."""
import argparse
import hashlib
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from models.scan_dispatch import (
    ScanMeasurement,
    ScanProfileKey,
    detect_capabilities,
    execute_scan,
    plan_scan,
    select_profiled_scan,
)
from scripts.validate_pallas_native import EXPECTED_CASES, clean_git_revision, package_version
from models.scan_profile_catalog import SCHEMA_VERSION, runtime_identity, validate_target


def require_native_evidence(evidence, *, platform, kind, versions, runtime_id, revision):
    """Match reviewed local reports to the exact native execution environment."""
    if platform not in ("tpu", "gpu") or not isinstance(evidence, dict):
        raise ValueError("Native Pallas requires TPU/GPU evidence")
    if evidence.get("accepted") is not True or evidence.get("revision") != revision:
        raise ValueError("Native evidence is not accepted for this revision")
    if platform == "tpu":
        from scripts.validate_rd10 import SOURCE_SHA256, classify_repro, upstream_status
        rows = evidence.get("reproductions")
        try:
            valid_rows = (isinstance(rows, list) and upstream_status(rows) == "pass"
                          and all(classify_repro(row["process"], row["mode"], versions) == "pass"
                                  for row in rows))
        except (KeyError, TypeError, AttributeError, ValueError):
            valid_rows = False
        if (evidence.get("upstream_status") != "pass"
                or evidence.get("source_sha256") != SOURCE_SHA256 or not valid_rows):
            raise ValueError("RD-10 upstream evidence is incomplete or invalid")
        native = evidence.get("capibara")
        preflight = evidence.get("preflight", {})
        if (not isinstance(preflight, dict) or evidence.get("runtime_id") != runtime_id
                or preflight.get("versions") != versions
                or preflight.get("devices") != [{"platform": platform, "device_kind": kind}]
                or preflight.get("backend") != platform or preflight.get("process_count") != 1):
            raise ValueError("RD-10 environment does not match")
    else:
        native = evidence
    if not isinstance(native, dict):
        raise ValueError("Missing native Capibara report")
    selected, passed = native.get("selected"), native.get("passed")
    if (native.get("accepted") is not True or native.get("exit_code") != 0
            or native.get("problems") != [] or native.get("revision") != revision
            or native.get("runtime_id") != runtime_id or native.get("versions") != versions
            or native.get("target") != platform or native.get("expected_device_kind") != kind
            or native.get("devices") != [{"platform": platform, "device_kind": kind}]
            or not isinstance(selected, list) or selected != passed
            or len(selected) != EXPECTED_CASES
            or not all(isinstance(node, str) and f"native_{platform}" in node for node in selected)
            or len(set(selected)) != EXPECTED_CASES):
        raise ValueError("Native Capibara report is incompatible or incomplete")


def compiler_memory(compiled):
    """Compiler-reported buffer estimates, not measured device peak."""
    try:
        stats = compiled.memory_analysis()
    except (AttributeError, NotImplementedError, RuntimeError, ValueError):
        return None
    if stats is None:
        return None
    fields = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
              "alias_size_in_bytes", "generated_code_size_in_bytes")
    values = {}
    for field in fields:
        value = getattr(stats, field, None)
        values[field] = value if type(value) is int and value >= 0 else None
    essential = [values[field] for field in fields[:4]]
    if any(v is None for v in essential):
        values["estimated_data_bytes"] = None
    else:
        args, out, temp, alias = essential
        values["estimated_data_bytes"] = args + out + temp - alias if alias <= args + out else None
    return values


def device_memory(device):
    """Global allocator telemetry, possibly absent/cumulative; never a kernel peak."""
    try:
        stats = device.memory_stats()
    except (AttributeError, NotImplementedError, RuntimeError, ValueError):
        return None
    if not isinstance(stats, dict):
        return None
    keys = ("bytes_in_use", "peak_bytes_in_use", "bytes_limit", "pool_bytes", "peak_pool_bytes")
    return {k: stats[k] for k in keys if type(stats.get(k)) is int and stats[k] >= 0} or None


def rotated_order(items, repetition):
    if not items:
        return []
    offset = repetition % len(items)
    return items[offset:] + items[:offset]


def timing_summary(samples, positions):
    if not samples or not all(isfinite(x) and x > 0 for x in samples):
        return None
    med = median(samples)
    return dict(median_seconds=med, min_seconds=min(samples), max_seconds=max(samples),
                median_positions_per_second=positions / med)


def benchmark(key, capabilities, *, coefficient_budget, chunks=(16, 32, 64),
              repetitions=5, seed=0, native_evidence_path=None, runtime_id=None):
    """Single-device synthetic recurrence; no external data, no training jobs."""
    import jax
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from models.cpu_scan import cpu_scan

    devices = jax.local_devices()
    if len(devices) != 1 or jax.process_count() != 1:
        raise ValueError("Expose exactly one accelerator for this pilot")
    device = devices[0]
    if capabilities != detect_capabilities(device):
        raise ValueError("Provided capabilities do not match the actual accelerator")
    if not 3 <= repetitions <= 20 or len(chunks) > 8:
        raise ValueError("Use 3–20 repetitions and at most eight chunks")
    if key.dtype not in ("float32", "bfloat16") or key.workload != "forward_backward":
        raise ValueError("Unsupported dtype or workload")
    if (key.platform, key.device_kind) != (capabilities.platform, capabilities.device_kind):
        raise ValueError("Device mismatch")
    if not key.runtime_id:
        raise ValueError("Runtime ID is required")
    shape = dict(batch=key.batch, length=key.length, dim=key.dim,
                 state_size=key.state_size, coefficient_budget=coefficient_budget)
    baseline = plan_scan(capabilities, **shape, mode="sequential")
    b, l, d, n = key.batch, key.length, key.dim, key.state_size
    # Conservative work cap, not a memory guarantee.
    if b * l * d * n > 16_777_216:
        raise ValueError("Pilot shape exceeds the bounded workload")
    plans = [baseline]
    for chunk in chunks:
        plan = plan_scan(capabilities, **shape, mode="chunked", chunk_size=chunk)
        if plan not in plans:
            plans.append(plan)
    specs = [(f"xla_{p.mode}_{p.chunk_size}", p) for p in plans]
    provenance = None
    if native_evidence_path is not None:
        if not capabilities.pallas_importable or d % 128 or n % 8:
            raise ValueError("Pallas prototype requires importable Pallas, D multiple 128 and N multiple 8")
        versions = dict(jax=jax.__version__, jaxlib=jaxlib.__version__, libtpu=package_version("libtpu"))
        identity = f"{runtime_id}|jax={jax.__version__}|jaxlib={jaxlib.__version__}"
        if not runtime_id or key.runtime_id != identity or jax.default_backend() != device.platform:
            raise ValueError("Native runtime identity/backend mismatch")
        revision = clean_git_revision()
        data = Path(native_evidence_path).read_bytes()
        evidence = json.loads(data)
        require_native_evidence(evidence, platform=device.platform, kind=device.device_kind,
                                versions=versions, runtime_id=runtime_id, revision=revision)
        provenance = dict(sha256=hashlib.sha256(data).hexdigest(),
                          revision=revision, runtime_id=runtime_id, versions=versions)
        specs.append(("pallas_native", None))

    rng = np.random.default_rng(seed)
    dtype = getattr(jnp, key.dtype)

    def arr(shape, scale):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype=dtype)

    x = arr((b, l, d), .2)
    dt = jnp.full_like(x, .1)
    A = -jnp.abs(arr((d, n), .5))
    B, C = arr((b, l, n), .3), arr((b, l, n), .3)
    h = arr((b, d, n), .2).astype(jnp.float32)
    positions = jnp.arange(l)[None, :]
    valid = jnp.broadcast_to(positions % 7 != 3, (b, l))
    reset = jnp.broadcast_to(positions % 5 == 3, (b, l))
    args = (dt, A, B, C, x, h, valid, reset)

    def sync(tree):
        for leaf in jax.tree_util.tree_leaves(tree):
            leaf.block_until_ready()
        return tree

    def host(tree):
        return [np.asarray(v, dtype=np.float32) for v in jax.tree_util.tree_leaves(tree)]

    sync(args)
    oracle = cpu_scan(*[np.asarray(v, dtype=np.float32) for v in args[:5]],
                      np.asarray(valid), initial_state=np.asarray(h), reset=np.asarray(reset))
    records, measurements, active = [], [], []
    expected = None
    tol = 2e-3 if key.dtype == "bfloat16" else 2e-5

    def matches(actual):
        (_, (y, state)), _ = actual
        leaves = host(actual)
        return (all(v.shape == o.shape and np.allclose(np.asarray(v), o, atol=tol, rtol=tol)
                    for v, o in zip((y, state), oracle))
                and len(leaves) == len(expected)
                and all(a.shape == e.shape and np.all(np.isfinite(a))
                        and np.allclose(a, e, atol=tol, rtol=tol)
                        for a, e in zip(leaves, expected)))

    before = device_memory(device)
    for label, plan in specs:
        record = dict(candidate=label, plan=asdict(plan) if plan is not None else None,
                      validated=False, seconds=[], median_seconds=None, compiler_memory=None)
        records.append(record)

        def objective(dt, A, B, C, x, h, valid, reset, plan=plan):
            if plan is None:
                from models.pallas_scan import pallas_scan
                y, state = pallas_scan(dt, A, B, C, x, valid, initial_state=h,
                                       reset=reset, interpret=False, target=device.platform)
            else:
                y, state = execute_scan(plan, dt, A, B, C, x, valid,
                                        initial_state=h, reset=reset)
            loss = jnp.mean(y * y) + .3 * jnp.mean(state * state)
            return loss, (y, state)

        # Return full forward outputs, loss and all six gradients.
        fn = jax.jit(jax.value_and_grad(objective, argnums=tuple(range(6)), has_aux=True))
        started = perf_counter()
        try:
            compiled = fn.lower(*args).compile()
            record["compile_seconds"] = perf_counter() - started
            record["compiler_memory"] = compiler_memory(compiled)
            actual = sync(compiled(*args))
            if plan == baseline:
                expected = host(actual)
            if not matches(actual):
                raise ValueError("Forward oracle or gradient parity failed")
            record["validated"] = True
            active.append((record, plan, compiled))
        except (RuntimeError, ValueError) as exc:
            if plan == baseline:
                raise
            record["error"] = f"{type(exc).__name__}: {exc}"

    # Warm all candidates, rotate order each round. Host comparisons are outside timing.
    order_log = []
    for rep in range(repetitions):
        order = rotated_order(active, rep)
        order_log.append([record["candidate"] for record, _, _ in order if record["validated"]])
        for record, plan, compiled in order:
            if not record["validated"]:
                continue
            try:
                started = perf_counter()
                actual = sync(compiled(*args))
                duration = perf_counter() - started
                if not matches(actual):
                    raise ValueError("Timed result failed numerical parity")
                record["seconds"].append(duration)
            except (RuntimeError, ValueError) as exc:
                if plan == baseline:
                    raise
                record["validated"] = False
                record["error"] = f"{type(exc).__name__}: {exc}"
    for record, plan, _ in active:
        summary = timing_summary(record["seconds"], b * l)
        if record["validated"] and len(record["seconds"]) == repetitions and summary:
            record.update(summary)
            if plan is not None:
                measurements.append(ScanMeasurement(key, plan, summary["median_seconds"],
                                                    repetitions, True))
        else:
            record["validated"] = False
            if plan == baseline:
                raise RuntimeError("Baseline timing was incomplete or invalid")
    baseline_seconds = records[0]["median_seconds"]
    for record in records:
        if record["validated"]:
            record["speedup_vs_xla_sequential"] = baseline_seconds / record["median_seconds"]
    selected = select_profiled_scan(capabilities, key, coefficient_budget=coefficient_budget,
                                    measurements=measurements)
    return dict(key=asdict(key), seed=seed, tolerance=tol,
                coefficient_budget=coefficient_budget, measurements=records,
                selected=asdict(selected), round_order=order_log, peak_memory_bytes=None,
                global_allocator_before=before, global_allocator_after=device_memory(device),
                native_evidence=provenance,
                scope="synthetic single-device forward+backward; no Pallas promotion",
                memory_scope="compiler estimates and cumulative allocator snapshots, not measured kernel peak")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-id", required=True,
                        help="Code revision + driver/libtpu + compiler/device configuration")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--state-size", type=int, default=8)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--coefficient-budget", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--chunks", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--describe-target", action="store_true",
                        help="Capture exact target identity without benchmarking (no allocation)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--native-evidence", type=Path,
                        help="RD-10 combined report (TPU) or native gate report (GPU), same revision")
    parser.add_argument("--report", type=Path, help="Optional fresh JSON evidence file")
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error("Choose a fresh report path")
    import jax
    import jaxlib

    devices = jax.local_devices()
    if len(devices) != 1 or jax.process_count() != 1:
        parser.error("Expose exactly one accelerator for this pilot")
    caps = detect_capabilities(devices[0])
    versions = dict(jax=jax.__version__, jaxlib=jaxlib.__version__, libtpu=package_version("libtpu"))
    identity = runtime_identity(args.runtime_id, versions)
    key = ScanProfileKey(caps.platform, caps.device_kind, identity, args.batch, args.length,
                         args.dim, args.state_size, args.dtype)
    if args.describe_target and args.native_evidence is not None:
        parser.error("Target description is XLA-only")
    # Persisted evidence and target capture require a verified clean checkout.
    target = None
    if args.report is not None or args.describe_target:
        if jax.default_backend() != caps.platform:
            parser.error("Default backend does not match the exposed accelerator")
        target = dict(schema_version=SCHEMA_VERSION, key=asdict(key),
                      environment=dict(revision=clean_git_revision(), runtime_id=args.runtime_id,
                                       versions=versions, platform=caps.platform,
                                       device_kind=caps.device_kind, process_count=1, device_count=1),
                      coefficient_budget=args.coefficient_budget,
                      requested_chunks=args.chunks, repetitions=args.repetitions)
        validate_target(target)
    if args.describe_target:
        result = target
    else:
        if not 0 <= args.seed <= 2**32 - 1:
            parser.error("Seed out of bounds")
        result = benchmark(key, caps, coefficient_budget=args.coefficient_budget,
                           chunks=args.chunks, repetitions=args.repetitions, seed=args.seed,
                           native_evidence_path=args.native_evidence, runtime_id=args.runtime_id)
        if target is not None:
            if clean_git_revision() != target["environment"]["revision"]:
                raise ValueError("Checkout changed during benchmark")
            result["profile_target"] = target
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Opt-in XLA data-parallel scan pilot on 2–8 already exposed devices.

One process only. CPU logical devices are simulation, not physical accelerators.
No remote launch, dependency installation or Pallas execution.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from scan_profiles.catalog import canonical, runtime_identity, validate_target, validate_report
from scan_profiles.distributed import DISTRIBUTED_SCHEMA_VERSION, KINDS, SCHEME, paired_order
from scan_profiles.policy import ScanProfileKey
from scripts.benchmark_scan_dispatch import compiler_memory, device_memory, rotated_order, timing_summary
from scripts.validate_pallas_native import clean_git_revision, package_version


def device_identity(device):
    coords = getattr(device, "coords", None) if device.platform == "tpu" else None
    core = getattr(device, "core_on_chip", None) if device.platform == "tpu" else None
    return dict(id=int(device.id), process_index=int(device.process_index),
                device_kind=device.device_kind, coords=[int(v) for v in coords] if coords is not None else None,
                core_on_chip=int(core) if core is not None else None)


def capture_target(*, platform, expected_devices, runtime_id, batch, length, dim, state_size,
                   dtype, coefficient_budget, chunks, repetitions):
    import jax
    import jaxlib
    devices = jax.local_devices()
    if (platform not in KINDS or jax.default_backend() != platform or jax.process_count() != 1
            or jax.process_index() != 0 or len(devices) != expected_devices
            or jax.device_count() != expected_devices or not 2 <= expected_devices <= 8
            or any(d.platform != platform or d.device_kind != devices[0].device_kind for d in devices)):
        raise ValueError("Exactly the requested homogeneous local devices must already be exposed")
    versions = dict(jax=jax.__version__, jaxlib=jaxlib.__version__, libtpu=package_version("libtpu"))
    kind = devices[0].device_kind
    key = ScanProfileKey(platform, kind, runtime_identity(runtime_id, versions), batch, length,
                         dim, state_size, dtype)
    target = dict(schema_version=DISTRIBUTED_SCHEMA_VERSION, key=asdict(key),
                  environment=dict(revision=clean_git_revision(), runtime_id=runtime_id, versions=versions,
                                   platform=platform, device_kind=kind, process_count=1,
                                   device_count=expected_devices),
                  topology=dict(scheme=SCHEME, execution_class=KINDS[platform], axis="data",
                                local_device_count=expected_devices, global_device_count=expected_devices,
                                global_batch=batch * expected_devices,
                                devices=[device_identity(d) for d in devices]),
                  coefficient_budget=coefficient_budget, requested_chunks=list(chunks), repetitions=repetitions)
    validate_target(target)
    return target


def recapture(target):
    key, env = target["key"], target["environment"]
    return capture_target(platform=key["platform"], expected_devices=env["device_count"],
                          runtime_id=env["runtime_id"], batch=key["batch"], length=key["length"],
                          dim=key["dim"], state_size=key["state_size"], dtype=key["dtype"],
                          coefficient_budget=target["coefficient_budget"],
                          chunks=target["requested_chunks"], repetitions=target["repetitions"])


def benchmark(target, *, seed):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from models.cpu_scan import cpu_scan
    from models.scan_dispatch import execute_scan

    key, _, plans = validate_target(target)
    if target["schema_version"] != DISTRIBUTED_SCHEMA_VERSION:
        raise ValueError("Distributed v2 target required")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed out of bounds")
    if canonical(recapture(target)) != canonical(target):
        raise ValueError("Actual environment changed before campaign")
    devices = jax.local_devices()
    count, reps = len(devices), target["repetitions"]
    b, l, d, n = key.batch, key.length, key.dim, key.state_size
    tol = 2e-3 if key.dtype == "bfloat16" else 2e-5
    dtype = getattr(jnp, key.dtype)
    rng = np.random.default_rng(seed)

    def arr(shape, scale, dt=dtype):
        return np.asarray(rng.standard_normal(shape) * scale, dtype=dt)

    x = arr((count, b, l, d), .2)
    dt = np.full(x.shape, .1, dtype=dtype)
    # Replicated shared parameter and collective gradient are explicitly FP32.
    shared_a = -np.abs(arr((d, n), .5, np.float32))
    a = np.broadcast_to(shared_a, (count, d, n)).copy()
    bb, cc = arr((count, b, l, n), .3), arr((count, b, l, n), .3)
    h = arr((count, b, d, n), .2, np.float32)
    positions = np.arange(l)[None, None, :] + np.arange(count)[:, None, None]
    valid = np.broadcast_to(positions % 7 != 3, (count, b, l)).copy()
    reset = np.broadcast_to(positions % 5 == 3, (count, b, l)).copy()
    host_args = (dt, a, bb, cc, x, h, valid, reset)

    def sync(tree):
        for leaf in jax.tree_util.tree_leaves(tree):
            leaf.block_until_ready()
        return tree

    def host(tree):
        return [np.asarray(v, dtype=np.float32) for v in jax.tree_util.tree_leaves(tree)]

    def shard(value):
        return jax.device_put_sharded([value[i] for i in range(count)], devices)

    def snapshot():
        return [dict(device_id=int(dev.id), stats=device_memory(dev)) for dev in devices]

    before = snapshot()
    sharded = sync(tuple(shard(value) for value in host_args))
    single = sync(tuple(jax.device_put(value, devices[0]) for value in host_args))
    oracle = [cpu_scan(*[np.asarray(value[i], dtype=np.float32) for value in host_args[:5]],
                       valid[i], initial_state=h[i], reset=reset[i]) for i in range(count)]
    oracle_y, oracle_h = (np.stack(items) for items in zip(*oracle))

    def local_gradient(plan):
        def objective(dt, a, b, c, x, h, valid, reset):
            y, state = execute_scan(plan, dt, a, b, c, x, valid, initial_state=h, reset=reset)
            return jnp.mean(y * y) + .3 * jnp.mean(state * state), (y, state)
        return jax.value_and_grad(objective, argnums=tuple(range(6)), has_aux=True)

    def distributed_fn(plan):
        gradient = local_gradient(plan)

        def step(*args):
            result, grads = gradient(*args)
            # Other gradients remain local; only the replicated A is reduced.
            aggregate = jax.lax.pmean(grads[1].astype(jnp.float32), "data")
            return result, (grads[0], aggregate, *grads[2:])
        return jax.pmap(step, axis_name="data", devices=devices)

    gradient = local_gradient(plans[0])

    def single_reference(*args):
        result, grads = jax.vmap(gradient)(*args)
        mean_a = jnp.mean(grads[1].astype(jnp.float32), axis=0)
        aggregate = jnp.broadcast_to(mean_a, grads[1].shape)
        return result, (grads[0], aggregate, *grads[2:])

    reference = jax.jit(single_reference, device=devices[0]).lower(*single).compile()
    ref_actual = sync(reference(*single))
    expected = host(ref_actual)

    def matches(actual):
        (_, (y, state)), _ = actual
        leaves = host(actual)
        return (np.asarray(y).shape == oracle_y.shape and np.asarray(state).shape == oracle_h.shape
                and np.allclose(np.asarray(y), oracle_y, atol=tol, rtol=tol)
                and np.allclose(np.asarray(state), oracle_h, atol=tol, rtol=tol)
                and len(leaves) == len(expected)
                and all(a.shape == e.shape and np.all(np.isfinite(a))
                        and np.allclose(a, e, atol=tol, rtol=tol) for a, e in zip(leaves, expected)))

    if not matches(ref_actual):
        raise ValueError("Single-device reference failed forward oracle or gradient finiteness")
    records, active = [], []
    for plan in plans:
        label = f"xla_{plan.mode}_{plan.chunk_size}"
        started = perf_counter()
        compiled = distributed_fn(plan).lower(*sharded).compile()
        compile_seconds = perf_counter() - started
        if not matches(sync(compiled(*sharded))):
            raise ValueError("Distributed forward/gradient/reduction parity failed")
        row = dict(candidate=label, plan=asdict(plan), validated=True, seconds=[],
                   compile_seconds=compile_seconds, compiler_memory=compiler_memory(compiled))
        records.append(row)
        active.append((row, compiled))

    def time_checked(fn, args, check):
        started = perf_counter()
        value = sync(fn(*args))
        elapsed = perf_counter() - started
        if not check(value):
            raise ValueError("Timed result failed numerical validation")
        return elapsed

    order_log = []
    for rep in range(reps):
        order = rotated_order(active, rep)
        order_log.append([row["candidate"] for row, _ in order])
        for row, compiled in order:
            row["seconds"].append(time_checked(compiled, sharded, matches))
    for row in records:
        summary = timing_summary(row["seconds"], count * b * l)
        if summary is None:
            raise ValueError("Invalid candidate timing")
        row.update(summary)

    def pair(first, second, calls):
        # Warm both independently, then alternate order on each paired repeat.
        for fn, args, check in calls.values():
            if not check(sync(fn(*args))):
                raise ValueError("Paired warmup failed")
        order = paired_order(first, second, reps)
        samples = {first: [], second: []}
        for names in order:
            for name in names:
                fn, args, check = calls[name]
                samples[name].append(time_checked(fn, args, check))
        return dict(validated=True, round_order=order,
                    series={name: dict(seconds=values, median_seconds=median(values))
                            for name, values in samples.items()})

    scaling = pair("single_device_vmap", "multi_device_pmap",
                   {"single_device_vmap": (reference, single, matches),
                    "multi_device_pmap": (active[0][1], sharded, matches)})

    # A separate collective microbenchmark of the same logical FP32 payload;
    # neither timing nor payload size represents physical link traffic.
    payload = (np.arange(count, dtype=np.float32)[:, None, None]
               + np.arange(d * n, dtype=np.float32).reshape(1, d, n) / (d * n))
    payload = sync(shard(payload))
    payload_host = np.asarray(payload)
    expected_mean = np.broadcast_to(payload_host.mean(axis=0) + 1., payload_host.shape)
    expected_local = payload_host + 1.
    mean_fn = jax.pmap(lambda v: jax.lax.pmean(v, "data") + 1., axis_name="data", devices=devices)
    local_fn = jax.pmap(lambda v: v + 1., devices=devices)
    collective = pair("pmean", "local_control", {
        "pmean": (mean_fn.lower(payload).compile(), (payload,),
                  lambda value: np.allclose(np.asarray(value), expected_mean, atol=2e-5, rtol=2e-5)),
        "local_control": (local_fn.lower(payload).compile(), (payload,),
                          lambda value: np.allclose(np.asarray(value), expected_local, atol=2e-5, rtol=2e-5)),
    })

    report = dict(profile_target=target, key=asdict(key), seed=seed, tolerance=tol,
                  coefficient_budget=target["coefficient_budget"], measurements=records,
                  round_order=order_log, native_evidence=None, peak_memory_bytes=None,
                  collective=dict(logical_payload_bytes_per_device=d * n * 4, pair=collective),
                  scaling=dict(global_batch=count * b, reference_device_id=int(devices[0].id), pair=scaling),
                  allocator_before=before, allocator_after=snapshot(),
                  scope="synthetic single-process pmap; shared A gradient reduction; no Pallas promotion",
                  memory_scope="pmap compiler estimates (backend-dependent) and cumulative per-device allocator snapshots; no measured kernel peak")
    if canonical(recapture(target)) != canonical(target):
        raise ValueError("Actual environment changed during campaign")
    validate_report(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=("cpu", "gpu", "tpu"))
    parser.add_argument("--expected-devices", required=True, type=int)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--batch-per-device", type=int, default=1)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--state-size", type=int, default=8)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--coefficient-budget", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--chunks", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--describe-target", action="store_true")
    parser.add_argument("--report", type=Path, required=True, help="Fresh report/target path")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a fresh report path")
    target = capture_target(platform=args.platform, expected_devices=args.expected_devices,
                            runtime_id=args.runtime_id, batch=args.batch_per_device, length=args.length,
                            dim=args.dim, state_size=args.state_size, dtype=args.dtype,
                            coefficient_budget=args.coefficient_budget, chunks=args.chunks,
                            repetitions=args.repetitions)
    result = target if args.describe_target else benchmark(target, seed=args.seed)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

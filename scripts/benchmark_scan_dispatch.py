"""Bounded opt-in XLA scan pilot: python -m scripts.benchmark_scan_dispatch."""
import argparse
import json
from dataclasses import asdict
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


def benchmark(key, capabilities, *, coefficient_budget, chunks=(16, 32, 64),
              repetitions=5, seed=0):
    """Single-device synthetic recurrence; no external data, no training jobs."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    devices = jax.local_devices()
    if len(devices) != 1 or jax.process_count() != 1:
        raise ValueError("Expose exactly one accelerator for this pilot")
    if capabilities != detect_capabilities(devices[0]):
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

    sync(args)
    records, measurements = [], []
    expected = None
    tol = 2e-3 if key.dtype == "bfloat16" else 2e-5
    for plan in plans:
        def objective(dt, A, B, C, x, h, valid, reset, plan=plan):
            y, state = execute_scan(plan, dt, A, B, C, x, valid,
                                    initial_state=h, reset=reset)
            loss = jnp.mean(y * y) + .3 * jnp.mean(state * state)
            return loss, (y, state)

        # Full forward outputs, loss and all six gradients are returned.
        # This prevents dead-code elimination of unused forward outputs.
        fn = jax.jit(jax.value_and_grad(objective, argnums=tuple(range(6)), has_aux=True))
        started = perf_counter()
        try:
            compiled = fn.lower(*args).compile()
            compile_seconds = perf_counter() - started
            actual = sync(compiled(*args))
        except (RuntimeError, ValueError) as exc:
            if plan == baseline:
                raise
            records.append(dict(plan=asdict(plan), validated=False,
                                error=f"{type(exc).__name__}: {exc}",
                                seconds=[], median_seconds=None))
            continue
        leaves = [np.asarray(v, dtype=np.float32)
                  for v in jax.tree_util.tree_leaves(actual)]
        if expected is None:
            expected = leaves
        valid_result = len(leaves) == len(expected) and all(
            a.shape == b.shape and np.all(np.isfinite(a))
            and np.allclose(a, b, atol=tol, rtol=tol)
            for a, b in zip(leaves, expected)
        )
        if plan == baseline and not valid_result:
            raise RuntimeError("Sequential baseline is non-finite")
        samples = []
        if valid_result:
            # Warm result above; synchronization on every timed iteration.
            try:
                for _ in range(repetitions):
                    started = perf_counter()
                    sync(compiled(*args))
                    samples.append(perf_counter() - started)
            except (RuntimeError, ValueError) as exc:
                if plan == baseline:
                    raise
                records.append(dict(plan=asdict(plan), validated=False,
                                    error=f"{type(exc).__name__}: {exc}",
                                    seconds=samples, median_seconds=None))
                continue
            measurements.append(ScanMeasurement(key, plan, median(samples),
                                                repetitions, True))
        records.append(dict(plan=asdict(plan), validated=bool(valid_result),
                            compile_seconds=compile_seconds, seconds=samples,
                            median_seconds=median(samples) if samples else None))
    selected = select_profiled_scan(capabilities, key, coefficient_budget=coefficient_budget,
                                    measurements=measurements)
    return dict(key=asdict(key), seed=seed, tolerance=tol,
                coefficient_budget=coefficient_budget, measurements=records,
                selected=asdict(selected), peak_memory_bytes=None,
                scope="synthetic single-device forward+backward; no native Pallas")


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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    import jax
    import jaxlib

    devices = jax.local_devices()
    if len(devices) != 1 or jax.process_count() != 1:
        parser.error("Expose exactly one accelerator for this pilot")
    caps = detect_capabilities(devices[0])
    identity = f"{args.runtime_id}|jax={jax.__version__}|jaxlib={jaxlib.__version__}"
    key = ScanProfileKey(caps.platform, caps.device_kind, identity, args.batch, args.length,
                         args.dim, args.state_size, args.dtype)
    result = benchmark(key, caps, coefficient_budget=args.coefficient_budget,
                       repetitions=args.repetitions, seed=args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

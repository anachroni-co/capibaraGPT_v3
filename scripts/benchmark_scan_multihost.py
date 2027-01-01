"""Coordinated XLA scan diagnostic on an already allocated JAX topology.

The local harness launches only two CPU processes. The worker does not schedule
remote jobs; each authorized rank must be launched by the existing allocation.
"""
import argparse
import os
import socket
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter, sleep
from uuid import uuid4

from scan_profiles.catalog import MAX_REPORT_BYTES, canonical, runtime_identity
from scan_profiles.distributed import KINDS
from scan_profiles.multihost import (
    MAX_LOCAL_DEVICES, MAX_PROCESSES, MAX_RANK_BYTES, PROTOCOL, MultiHostEvidenceCatalog,
    assemble, campaign_identity, labels_and_orders, validate_rank, validate_target,
)
from scan_profiles.policy import ScanProfileKey


def capture(args, jax, *, protocol=PROTOCOL, validator=validate_target):
    import jaxlib
    from scripts.benchmark_scan_distributed import device_identity
    from scripts.validate_pallas_native import clean_git_revision, package_version

    devices, local = jax.devices(), jax.local_devices()
    total = args.process_count * args.local_devices
    if (jax.process_count() != args.process_count or jax.process_index() != args.rank
            or jax.default_backend() != args.platform or len(local) != args.local_devices
            or len(devices) != total or any(d.platform != args.platform for d in devices)
            or [device_identity(d) for d in local] !=
            [device_identity(d) for d in devices if d.process_index == args.rank]):
        raise ValueError("Observed runtime does not match planned topology")
    versions = dict(jax=jax.__version__, jaxlib=jaxlib.__version__, libtpu=package_version("libtpu"))
    kind = devices[0].device_kind
    key = ScanProfileKey(args.platform, kind, runtime_identity(args.runtime_id, versions),
                         args.batch_per_device, args.length, args.dim, args.state_size, args.dtype)
    target = dict(protocol=protocol, key=asdict(key),
                  environment=dict(revision=clean_git_revision(), runtime_id=args.runtime_id,
                                   versions=versions, platform=args.platform, device_kind=kind,
                                   process_count=args.process_count, device_count=total),
                  topology=dict(scheme="pmap_shared_a_fp32", execution_class=KINDS[args.platform],
                                axis="data", local_device_count=args.local_devices,
                                global_batch=total * key.batch, devices=[device_identity(d) for d in devices]),
                  coefficient_budget=args.coefficient_budget, requested_chunks=args.chunks,
                  repetitions=args.repetitions)
    validator(target)
    return target


def prepare_workload(target, key, plans, *, seed, rank, consensus_hash, jax):
    import jax.numpy as jnp
    import numpy as np
    from models.cpu_scan import cpu_scan
    from models.scan_dispatch import execute_scan

    count, local = target["environment"]["device_count"], target["topology"]["local_device_count"]
    offset = rank * local
    selection = slice(offset, offset + local)
    devices = jax.local_devices()

    def sync(tree):
        return jax.tree_util.tree_map(lambda v: v.block_until_ready(), tree)

    def shard(value):
        return jax.device_put_sharded(list(value), devices)

    # Prove the same campaign is observed across all global axis members.
    # A fixed-size rendezvous precedes all shape-dependent scan collectives.
    def rendezvous(value):
        index = jax.lax.axis_index("data")
        return (jax.lax.all_gather(value, "data"), index,
                jax.lax.psum(index + 1, "data"))

    signature = np.broadcast_to(np.array(list(bytes.fromhex(consensus_hash)), dtype=np.int32),
                                (local, 32)).copy()
    signature = sync(shard(signature))
    handshake = jax.pmap(rendezvous, axis_name="data")

    def barrier():
        gathered, indices, sums = (np.asarray(v) for v in sync(handshake(signature)))
        if (not np.array_equal(gathered, np.broadcast_to(np.array(list(bytes.fromhex(consensus_hash)),
                         dtype=np.int32), (local, count, 32)))
                or not np.array_equal(indices, np.arange(offset, offset + local))
                or not np.array_equal(sums, np.full(local, count * (count + 1) // 2))):
            raise ValueError("Cross-process campaign consensus or collective witness failed")
        return dict(sha256=consensus_hash, axis_indices=indices.tolist(), axis_sums=sums.tolist())

    consensus = barrier()
    b, l, d, n = key.batch, key.length, key.dim, key.state_size
    dtype = getattr(jnp, key.dtype)
    tol = 2e-3 if key.dtype == "bfloat16" else 2e-5
    rng = np.random.default_rng(seed)

    def arr(shape, scale, dt=dtype):
        return np.asarray(rng.standard_normal(shape) * scale, dtype=dt)

    x = arr((count, b, l, d), .2)
    dt = np.full(x.shape, .1, dtype=dtype)
    shared_a = -np.abs(arr((d, n), .5, np.float32))
    a = np.broadcast_to(shared_a, (count, d, n)).copy()
    bb, cc = arr((count, b, l, n), .3), arr((count, b, l, n), .3)
    h = arr((count, b, d, n), .2, np.float32)
    positions = np.arange(l)[None, None, :] + np.arange(count)[:, None, None]
    valid = np.broadcast_to(positions % 7 != 3, (count, b, l)).copy()
    reset = np.broadcast_to(positions % 5 == 3, (count, b, l)).copy()
    host_args = (dt, a, bb, cc, x, h, valid, reset)
    sharded = sync(tuple(shard(value[selection]) for value in host_args))

    def local_gradient(plan):
        def objective(dt, a, b, c, x, h, valid, reset):
            y, state = execute_scan(plan, dt, a, b, c, x, valid, initial_state=h, reset=reset)
            return jnp.mean(y * y) + .3 * jnp.mean(state * state), (y, state)
        return jax.value_and_grad(objective, argnums=tuple(range(6)), has_aux=True)

    def reference(*values):
        result, grads = jax.vmap(local_gradient(plans[0]))(*values)
        mean_a = jnp.mean(grads[1].astype(jnp.float32), axis=0)
        aggregate = jnp.broadcast_to(mean_a, grads[1].shape)
        return result, (grads[0], aggregate, *grads[2:])

    def make_checker():
        # Each rank independently runs the whole bounded global reference on one
        # local device, without a collective. NumPy checks its local forward/state.
        oracle = [cpu_scan(*[np.asarray(value[i], dtype=np.float32) for value in host_args[:5]],
                           valid[i], initial_state=h[i], reset=reset[i])
                  for i in range(offset, offset + local)]
        oracle_y, oracle_h = (np.stack(items) for items in zip(*oracle))

        whole = sync(tuple(jax.device_put(value, devices[0]) for value in host_args))
        expected = sync(jax.jit(reference, device=devices[0])(*whole))
        expected_leaves = [np.asarray(v, dtype=np.float32)[selection]
                           for v in jax.tree_util.tree_leaves(expected)]

        def check(value):
            (_, (y, state)), grads = value
            leaves = [np.asarray(v, dtype=np.float32) for v in jax.tree_util.tree_leaves(value)]
            if (np.asarray(y).shape != oracle_y.shape or np.asarray(state).shape != oracle_h.shape
                    or not np.allclose(np.asarray(y), oracle_y, atol=tol, rtol=tol)
                    or not np.allclose(np.asarray(state), oracle_h, atol=tol, rtol=tol)
                    or len(grads) != 6 or grads[1].dtype != jnp.float32
                    or len(leaves) != len(expected_leaves)
                    or not all(a.shape == e.shape and np.all(np.isfinite(a))
                               and np.allclose(a, e, atol=tol, rtol=tol)
                               for a, e in zip(leaves, expected_leaves))):
                raise ValueError("Forward/state, six gradients or FP32 shared A reduction failed")

        return check

    def candidate(plan):
        gradient = local_gradient(plan)

        def step(*values):
            result, grads = gradient(*values)
            aggregate = jax.lax.pmean(grads[1].astype(jnp.float32), "data")
            return result, (grads[0], aggregate, *grads[2:])
        # With multiple processes JAX's implicit global device mapping is
        # required. All ranks call pmaps in identical order.
        return jax.pmap(step, axis_name="data")

    def to_host(value):
        return jax.tree_util.tree_map(lambda v: np.asarray(v).copy(), value)

    return dict(barrier=barrier, sync=sync, make_checker=make_checker, candidate=candidate,
                to_host=to_host, sharded=sharded, consensus=consensus, devices=devices)


def benchmark(args, jax):
    target = capture(args, jax)
    key, plans = validate_target(target)
    consensus_hash = campaign_identity(target, args.campaign, args.seed)
    work = prepare_workload(target, key, plans, seed=args.seed, rank=args.rank,
                            consensus_hash=consensus_hash, jax=jax)
    barrier, sync, candidate, sharded = (work[k] for k in ("barrier", "sync", "candidate", "sharded"))
    consensus, devices = work["consensus"], work["devices"]
    check = work["make_checker"]()
    labels, orders = labels_and_orders(plans, args.repetitions)
    active, rows = {}, {}
    for plan, label in zip(plans, labels):
        fn = candidate(plan)
        barrier()
        check(sync(fn(*sharded)))  # Compile and numerical warmup outside timing.
        active[label] = fn
        rows[label] = dict(candidate=label, plan=asdict(plan), forward_oracle=True,
                           six_gradients=True, shared_a_reduced=True, seconds=[])

    for order in orders:
        for label in order:
            barrier()  # Alignment outside sample; no synchronized clocks assumed.
            started = perf_counter()
            value = sync(active[label](*sharded))
            elapsed = perf_counter() - started
            check(value)
            rows[label]["seconds"].append(elapsed)
    barrier()
    if canonical(capture(args, jax)) != canonical(target):
        raise ValueError("Observed runtime identity changed during campaign")
    report = dict(target=target, campaign=args.campaign, seed=args.seed, rank=args.rank,
                  local_device_ids=[int(d.id) for d in devices], consensus=consensus,
                  round_order=orders, measurements=[rows[label] for label in labels])
    raw = canonical(report).encode()
    validate_rank(raw)
    return raw


def write_fresh(path, raw):
    with path.open("xb") as file:
        file.write(raw)


def read_bounded(path, limit):
    with path.open("rb") as file:
        return file.read(limit + 1)


def worker(args):
    if (not 2 <= args.process_count <= MAX_PROCESSES or not 1 <= args.local_devices <= MAX_LOCAL_DEVICES
            or not 0 <= args.rank < args.process_count or not 15 <= args.initialization_timeout <= 300):
        raise ValueError("Invalid bounded worker topology or timeout")
    # Validate campaign before contacting a coordinator.
    campaign_identity({}, args.campaign, args.seed)
    import jax
    if args.platform == "cpu":
        # Explicit config is necessary on JAX 0.4.38; env var support came later.
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
    kwargs = dict(coordinator_address=args.coordinator, num_processes=args.process_count,
                  process_id=args.rank, initialization_timeout=args.initialization_timeout)
    if args.platform == "gpu":
        kwargs["local_device_ids"] = list(range(args.local_devices))
    jax.distributed.initialize(**kwargs)
    try:
        raw = benchmark(args, jax)
        write_fresh(args.report, raw)
    finally:
        jax.distributed.shutdown()


def local_campaign(args):
    """Two independent CPU processes, no emulator for their collective."""
    campaign = uuid4().hex
    with tempfile.TemporaryDirectory(prefix="capibara-scan-ranks-") as directory:
        root = Path(directory)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            coordinator = f"127.0.0.1:{sock.getsockname()[1]}"
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env.update(JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=1 --xla_cpu_multi_thread_eigen=false",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        children, logs = [], []
        try:
            for rank in range(2):
                log = (root / f"rank-{rank}.log").open("wb")
                logs.append(log)
                cmd = [sys.executable, "-m", "scripts.benchmark_scan_multihost", "worker",
                       "--platform", "cpu", "--process-count", "2", "--rank", str(rank),
                       "--local-devices", "1", "--coordinator", coordinator, "--campaign", campaign,
                       "--runtime-id", args.runtime_id, "--seed", str(args.seed),
                       "--report", str(root / f"rank-{rank}.json")]
                children.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            deadline = monotonic() + args.timeout
            while True:
                codes = [p.poll() for p in children]
                if any(code not in (0, None) for code in codes):
                    raise RuntimeError(f"Local rank failure: {codes}")
                if all(code == 0 for code in codes):
                    break
                if monotonic() >= deadline:
                    raise RuntimeError("Local campaign exceeded deadline")
                sleep(.1)
            raw = canonical(assemble([read_bounded(root / f"rank-{rank}.json", MAX_RANK_BYTES)
                                      for rank in range(2)])).encode()
            write_fresh(args.report, raw)
        except Exception:
            for log in logs:
                log.flush()
            for rank in range(len(logs)):
                path = root / f"rank-{rank}.log"
                with path.open("rb") as handle:
                    handle.seek(max(0, path.stat().st_size - 10000))
                    print(f"rank {rank}: {handle.read().decode(errors='replace')}", file=sys.stderr)
            raise
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()
            for log in logs:
                log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("worker")
    run.add_argument("--platform", required=True, choices=tuple(KINDS))
    run.add_argument("--process-count", type=int, required=True)
    run.add_argument("--rank", type=int, required=True)
    run.add_argument("--local-devices", type=int, required=True)
    run.add_argument("--coordinator", required=True)
    run.add_argument("--campaign", required=True)
    run.add_argument("--initialization-timeout", type=int, default=60)
    run.add_argument("--runtime-id", required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-per-device", type=int, default=1)
    run.add_argument("--length", type=int, default=16)
    run.add_argument("--dim", type=int, default=4)
    run.add_argument("--state-size", type=int, default=8)
    run.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    run.add_argument("--coefficient-budget", type=int, default=1024 * 1024)
    run.add_argument("--chunks", type=int, nargs="+", default=[4, 8])
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--report", type=Path, required=True)
    local = commands.add_parser("local")
    local.add_argument("--runtime-id", required=True)
    local.add_argument("--seed", type=int, default=0)
    local.add_argument("--timeout", type=int, default=180)
    local.add_argument("--report", type=Path, required=True)
    combine = commands.add_parser("assemble")
    combine.add_argument("--report", type=Path, required=True)
    combine.add_argument("ranks", type=Path, nargs="+")
    ingest = commands.add_parser("import")
    ingest.add_argument("--db", type=Path, required=True)
    ingest.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "worker":
        worker(args)
    elif args.action == "local":
        if not 30 <= args.timeout <= 300:
            parser.error("Local timeout must be 30–300 seconds")
        local_campaign(args)
    elif args.action == "assemble":
        if not 2 <= len(args.ranks) <= MAX_PROCESSES:
            parser.error("Expected two to four rank files")
        report = assemble([read_bounded(path, MAX_RANK_BYTES) for path in args.ranks])
        write_fresh(args.report, canonical(report).encode())
    else:
        catalog = MultiHostEvidenceCatalog(args.db)
        print(canonical(dict(inserted=catalog.import_report(read_bounded(args.report, MAX_REPORT_BYTES)))))


if __name__ == "__main__":
    main()

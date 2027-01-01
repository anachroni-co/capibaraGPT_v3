"""Plan, run inside existing allocations, assemble and import isolated XLA campaigns.

No cloud/Slurm dispatch. Each slot needs a fresh process group; the scheduler
must enforce the campaign's time/budget and cancel all ranks on failure.
"""
import argparse
import hashlib
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
from functools import lru_cache
from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter, sleep
from types import SimpleNamespace
from uuid import uuid4

from scan_profiles.catalog import canonical, read_json
from scan_profiles.multihost import digest
from scan_profiles.physical import (
    MAX_BUNDLE_BYTES, MAX_RANK_BYTES, MEMORY_SCOPE, PROTOCOL, PROVIDERS, SLOTS,
    PhysicalCampaignCatalog, assemble, compare_scaling, consensus_sha, manifest_sha, match_target,
    validate_manifest, validate_rank, validate_target,
)
from scripts.benchmark_scan_multihost import capture, prepare_workload, read_bounded, write_fresh

# Hash only explicitly relevant controls. Never print raw flags, paths, hostnames
# or the environment. This is scoped provenance, not a fully attested runtime.
FLAG_NAMES = ("XLA_FLAGS", "JAX_PLATFORMS", "JAX_PLATFORM_NAME", "JAX_ENABLE_X64",
              "JAX_DEFAULT_MATMUL_PRECISION", "XLA_PYTHON_CLIENT_PREALLOCATE",
              "XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_ALLOCATOR",
              "XLA_PYTHON_CLIENT_GPU_ALLOCATOR", "NCCL_ALGO", "NCCL_PROTO",
              "NCCL_DEBUG", "LIBTPU_INIT_ARGS", "TF_CPP_MIN_LOG_LEVEL")
CONFIG_NAMES = ("jax_enable_x64", "jax_default_matmul_precision", "jax_enable_compilation_cache",
                "jax_cpu_collectives_implementation", "jax_platforms", "jax_disable_jit")


@lru_cache(maxsize=4)
def _hash_library(path, identity):
    # Limit hashing work and reject files replaced during capture.
    h = hashlib.sha256()
    p = Path(path)
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    st = p.stat()
    if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != identity:
        raise ValueError("Loaded library changed while hashing")
    return h.hexdigest()


def loaded_libtpu():
    try:
        # Only the actual mapped library, never a guess at installation paths.
        paths = set()
        with Path("/proc/self/maps").open() as maps:
            for line in maps:
                parts = line.rstrip().split(maxsplit=5)
                if len(parts) == 6 and re.fullmatch(r"libtpu\.so(?:\.[0-9]+)*", Path(parts[5]).name):
                    paths.add(Path(parts[5]).resolve(strict=True))
        if len(paths) != 1:
            return None
        p = paths.pop()
        st = p.stat()
        if not p.is_file() or not 0 < st.st_size <= 2 * 1024**3:
            return None
        return _hash_library(str(p), (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))
    except OSError:
        return None


def gpu_driver():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                timeout=10, check=True)
        versions = set(result.stdout.strip().splitlines())
        if len(versions) == 1 and re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,4}", next(iter(versions))):
            return versions.pop()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def observe_runtime(m, rank, jax):
    import numpy as np
    backend = getattr(getattr(jax.local_devices()[0], "client", None), "platform_version", None)
    if not isinstance(backend, str) or not backend.strip():
        backend = None
    else:
        backend = backend.strip()
        if len(backend) > 1024 or not backend.isprintable():
            backend = None
    config = {k: str(jax.config.values.get(k)) for k in CONFIG_NAMES}
    flags = {k: os.environ.get(k) for k in FLAG_NAMES}
    allocation = None
    if m["provider"] == "mn5_h100":
        from training.hpc.jax_distributed import RuntimeTopology
        job = os.environ.get("SLURM_JOB_ID", "")
        if not re.fullmatch(r"[0-9]+", job):
            raise ValueError("MN5 worker requires an existing Slurm allocation")
        topo = RuntimeTopology.from_env(os.environ)
        if (topo.process_count, topo.process_index) != (m["process_count"], rank):
            raise ValueError("Slurm rank topology differs from manifest")
        allocation = digest(canonical([m["campaign"], m["allocation_label"], job]).encode())
    elif m["provider"] == "tpu_v5e":
        # Allocation label is externally reviewed; not a Cloud API attestation.
        allocation = digest(canonical([m["campaign"], m["allocation_label"]]).encode())
    return dict(backend_version=backend, python=platform.python_version(), numpy=np.__version__,
                flags_sha256=digest(canonical(dict(flags=flags, config=config)).encode()),
                driver_version=gpu_driver() if m["provider"] == "mn5_h100" else None,
                libtpu_sha256=loaded_libtpu() if m["provider"] == "tpu_v5e" else None,
                host_sha256=digest(canonical([m["campaign"], socket.gethostname()]).encode()),
                allocation_sha256=allocation)


def read_manifest(path):
    raw = read_bounded(path, 16 * 1024)
    if len(raw) > 16 * 1024:
        raise ValueError("Manifest exceeds size limit")
    m = read_json(raw)
    validate_manifest(m)
    return m


def worker(args):
    started = monotonic()
    m = read_manifest(args.manifest)
    if not 0 <= args.rank < m["process_count"] or not 0 <= args.slot < len(SLOTS):
        raise ValueError("Worker rank or slot outside manifest")
    if args.report.exists():
        raise ValueError("Report path already exists")
    seed, index = SLOTS[args.slot]
    rank = args.rank
    topology = SimpleNamespace(platform=PROVIDERS[m["provider"]], process_count=m["process_count"],
                               local_devices=m["local_devices"], rank=rank, runtime_id=m["runtime_id"],
                               batch_per_device=m["batch"], length=m["length"], dim=m["dim"],
                               state_size=m["state_size"], dtype=m["dtype"], chunks=[m["chunk"]],
                               coefficient_budget=m["coefficient_budget"], repetitions=m["repetitions"])
    if m["process_count"] > 1 and not args.coordinator:
        raise ValueError("Coordinator required for multi-process allocation")
    import jax
    # Fresh compilation; an external scheduler must ensure exclusive devices.
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_disable_jit", False)
    if m["provider"] == "ci_cpu":
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
    distributed = m["process_count"] > 1
    if distributed:
        kwargs = dict(coordinator_address=args.coordinator, num_processes=m["process_count"],
                      process_id=rank, initialization_timeout=min(60, m["wall_minutes"] * 60))
        if m["provider"] == "mn5_h100":
            kwargs["local_device_ids"] = list(range(m["local_devices"]))
        jax.distributed.initialize(**kwargs)
    try:
        from scripts.benchmark_scan_dispatch import device_memory
        target = capture(topology, jax, protocol=PROTOCOL, validator=validate_target)
        key, plans = match_target(m, target)
        runtime = observe_runtime(m, rank, jax)
        devices = jax.local_devices()

        def snapshot():
            return [dict(device_id=int(d.id), stats=device_memory(d)) for d in devices]

        # No scan/reference has been compiled or run in this process group.
        before = snapshot()
        work = prepare_workload(target, key, plans, seed=seed, rank=rank,
                                consensus_hash=consensus_sha(m, target, args.slot), jax=jax)
        barrier, sync, candidate, sharded, host = (work[k] for k in
            ("barrier", "sync", "candidate", "sharded", "to_host"))
        fn = candidate(plans[index])
        barrier()
        warm = sync(fn(*sharded))
        checked = [host(warm)]
        del warm
        seconds = []
        for _ in range(m["repetitions"]):
            barrier()
            start = perf_counter()
            value = sync(fn(*sharded))
            seconds.append(perf_counter() - start)
            checked.append(host(value))
            del value
        # Snapshot before the independent reference runs. Scope includes
        # initialization, inputs, collective rendezvous, compilation and execution.
        after = snapshot()
        check = work["make_checker"]()
        for value in checked:
            check(value)
        barrier()
        if (canonical(capture(topology, jax, protocol=PROTOCOL, validator=validate_target)) != canonical(target)
                or canonical(observe_runtime(m, rank, jax)) != canonical(runtime)):
            raise ValueError("Runtime identity changed during isolated slot")
        result = dict(manifest_sha256=manifest_sha(m), slot=args.slot, seed=seed, candidate=asdict(plans[index]),
                      rank=rank, process_nonce=uuid4().hex, target=target, runtime=runtime,
                      consensus=work["consensus"], local_device_ids=[int(d.id) for d in devices],
                      seconds=seconds, elapsed_seconds=monotonic() - started,
                      parity=dict(forward_state_numpy=True, six_gradients=True, shared_a_fp32=True,
                                  checked_samples=len(checked), tolerance=2e-3 if key.dtype == "bfloat16" else 2e-5),
                      allocator_before=before, allocator_after=after, memory_scope=MEMORY_SCOPE)
        raw = canonical(result).encode()
        validate_rank(m, raw)
    finally:
        if distributed:
            jax.distributed.shutdown()
    write_fresh(args.report, raw)


def make_manifest(args):
    m = dict(protocol=PROTOCOL, campaign=uuid4().hex, revision=args.revision, provider=args.provider,
             runtime_id=args.runtime_id, allocation_label=args.allocation_label,
             process_count=args.process_count, local_devices=args.local_devices, batch=args.batch,
             length=args.length, dim=args.dim, state_size=args.state_size, dtype=args.dtype,
             chunk=args.chunk, coefficient_budget=args.coefficient_budget, repetitions=args.repetitions,
             wall_minutes=args.wall_minutes, max_device_minutes=args.max_device_minutes)
    validate_manifest(m)
    return m


def cpu_local(args):
    from scripts.validate_pallas_native import clean_git_revision
    m = dict(protocol=PROTOCOL, campaign=uuid4().hex, revision=clean_git_revision(), provider="ci_cpu",
             runtime_id="ci-isolated-cpu", allocation_label="ci-local-only", process_count=2, local_devices=1,
             batch=1, length=16, dim=4, state_size=8, dtype=args.dtype, chunk=4, coefficient_budget=1024**2,
             repetitions=3, wall_minutes=2, max_device_minutes=24)
    validate_manifest(m)
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=1 --xla_cpu_multi_thread_eigen=false",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="capibara-physical-ci-") as directory:
        root = Path(directory)
        manifest = root / "manifest.json"
        write_fresh(manifest, canonical(m).encode())
        raws = []
        for slot in range(len(SLOTS)):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                coordinator = f"127.0.0.1:{sock.getsockname()[1]}"
            children, logs = [], []
            try:
                for rank in range(2):
                    log = (root / f"{slot}-{rank}.log").open("wb")
                    logs.append(log)
                    cmd = [sys.executable, "-m", "scripts.benchmark_scan_physical", "worker",
                           "--manifest", str(manifest), "--slot", str(slot), "--rank", str(rank),
                           "--coordinator", coordinator, "--report", str(root / f"{slot}-{rank}.json")]
                    children.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
                deadline = monotonic() + 120
                while True:
                    codes = [p.poll() for p in children]
                    if any(c not in (0, None) for c in codes):
                        raise RuntimeError(f"Local slot {slot} failed: {codes}")
                    if all(c == 0 for c in codes):
                        break
                    if monotonic() >= deadline:
                        raise RuntimeError(f"Local slot {slot} exceeded deadline")
                    sleep(.1)
                raws.extend(read_bounded(root / f"{slot}-{rank}.json", MAX_RANK_BYTES) for rank in range(2))
                print(f"Validated isolated CPU slot {slot}: seed/candidate {SLOTS[slot]}", flush=True)
            except Exception:
                for log in logs:
                    log.flush()
                for rank in range(len(logs)):
                    path = root / f"{slot}-{rank}.log"
                    with path.open("rb") as h:
                        h.seek(max(0, path.stat().st_size - 10000))
                        print(f"slot {slot}, rank {rank}: {h.read().decode(errors='replace')}", file=sys.stderr)
                raise
            finally:
                for p in children:
                    if p.poll() is None:
                        p.kill()
                    p.wait()
                for log in logs:
                    log.close()
        write_fresh(args.report, canonical(assemble(m, raws)).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    for flag in ("revision", "runtime-id", "allocation-label"):
        plan.add_argument("--" + flag, required=True)
    plan.add_argument("--provider", choices=("mn5_h100", "tpu_v5e"), required=True)
    for flag in ("process-count", "local-devices", "wall-minutes", "max-device-minutes"):
        plan.add_argument("--" + flag, required=True, type=int)
    for flag, default in (("batch", 1), ("length", 64), ("dim", 32), ("state-size", 8),
                          ("chunk", 16), ("coefficient-budget", 16 * 1024**2), ("repetitions", 3)):
        plan.add_argument("--" + flag, type=int, default=default)
    plan.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    plan.add_argument("--manifest", type=Path, required=True)
    run = commands.add_parser("worker")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--slot", type=int, required=True)
    run.add_argument("--rank", type=int, required=True)
    run.add_argument("--coordinator")
    run.add_argument("--report", type=Path, required=True)
    local = commands.add_parser("local")
    local.add_argument("--report", type=Path, required=True)
    local.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    combine = commands.add_parser("assemble")
    combine.add_argument("--manifest", type=Path, required=True)
    combine.add_argument("--report", type=Path, required=True)
    combine.add_argument("ranks", nargs="+", type=Path)
    ingest = commands.add_parser("import")
    ingest.add_argument("--db", type=Path, required=True)
    ingest.add_argument("bundle", type=Path)
    scaling = commands.add_parser("compare-scaling")
    scaling.add_argument("small", type=Path)
    scaling.add_argument("large", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        m = make_manifest(args)
        write_fresh(args.manifest, canonical(m).encode())
        print(canonical(dict(campaign=m["campaign"], slots=SLOTS,
                             planned_device_minutes=len(SLOTS) * m["process_count"] * m["local_devices"] * m["wall_minutes"],
                             submission_authorized=False)))
    elif args.action == "worker":
        worker(args)
    elif args.action == "local":
        cpu_local(args)
    elif args.action == "assemble":
        m = read_manifest(args.manifest)
        if len(args.ranks) != len(SLOTS) * m["process_count"]:
            parser.error("Expected all isolated slot/rank files")
        report = assemble(m, [read_bounded(path, MAX_RANK_BYTES) for path in args.ranks])
        write_fresh(args.report, canonical(report).encode())
        print(canonical(dict(status=report["status"], blockers=report["blockers"])))
    elif args.action == "compare-scaling":
        print(canonical(compare_scaling(read_bounded(args.small, MAX_BUNDLE_BYTES),
                                        read_bounded(args.large, MAX_BUNDLE_BYTES))))
    else:
        catalog = PhysicalCampaignCatalog(args.db)
        print(canonical(dict(inserted=catalog.import_bundle(read_bounded(args.bundle, MAX_BUNDLE_BYTES)))))


if __name__ == "__main__":
    main()

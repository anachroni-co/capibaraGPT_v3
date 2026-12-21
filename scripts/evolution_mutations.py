"""Small deterministic safety mutation suite; no dependency downloads."""
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "artifact alias": ('record["artifact"] not in artifacts', 'True'),
    "observation conflict": ('observation not in observations', 'True'),
    "rejection audit": ('rejected[ident] = {"reasons": reasons, "report": digest(report)}', 'pass'),
    "parent existence": ('require(ident in nodes, "Unknown parent")', 'require(True, "Unknown parent")'),
    "snapshot identity": ('runtime["model_config_sha256"] == record["config"]', 'True'),
    "resume step": ('node["step"] > parent["step"]', 'node["step"] >= parent["step"]'),
    "untrusted report": ('digest(report) in trusted_digests', 'True'),
    "integrity gate": ('report["integrity_ok"] and report["finite_ok"]', 'report["finite_ok"]'),
    "finite gate": ('report["finite_ok"] and report["regression_ok"]', 'report["regression_ok"]'),
    "regression gate": ('and report["regression_ok"] and', 'and True and'),
    "minimum": ('scores[k] >= obj["minimum"]', 'scores[k] >= 0'),
    "strict Pareto": ('any(a[k] > b[k] for k in a)', 'any(a[k] >= b[k] for k in a)'),
    "lineage compatibility": ('roots_a == roots_b', 'True'),
    "tensor compatibility": ('"config", "tokenizer", "tensors")))', '"config", "tokenizer")))'),
    "request binding": ('job == request(ident, record, spec, job["target"], job["max_minutes"], job["devices"])',
                        'True'),
}


STORE_MUTANTS = {
    "catalog membership": ('db.execute("SELECT 1 FROM artifacts WHERE sha256=?", (node["artifact"],)).fetchone()', 'True'),
    "batch lineage": ('e.lineage(list(items.values()))', 'pass'),
    "approval binding": ('e.digest(report) == approved_digest', 'True'),
    "receipt integrity": ('e.digest(payload) == receipt', 'True'),
    "receipt ambiguity": ('and ident not in evidence', 'and True'),
    "verified ranking gate": ('if i in verified}', 'if True}'),
    "scheduler ranking gate": ('if i in scheduler_verified}', 'if True}'),
    "scheduler receipt uniqueness": ('existing[0] == receipt', 'True'),
    "dispatch immutable binding": ('previous == (digest, canonical(binding))', 'True'),
    "scheduler observation integrity": ('e.digest(proof) == ident', 'True'),
    "cancelled dispatch": ('queued is None or not queued[0]', 'True'),
    "ranking integrity": ('e.digest(payload) == ident', 'True'),
}


INTEGRITY_MUTANTS = {
    "exact artifact bytes": ('sha.hexdigest() == node["artifact"]', 'True'),
    "tensor finiteness": ('(value[0] & mask) != mask', 'True'),
    "tensor schema": ('e.digest(schema) == node["tensors"]', 'True'),
    "parameter count": ('count == node["parameters"]', 'True'),
    "byte offsets": ('start == pos', 'True'),
    "trailing bytes": ('pos == before.st_size - 8 - size and not stream.read(1)', 'True'),
    "supported checkpoint kind": ('node["kind"] == "weights"', 'True'),
    "local catalog ownership": ('artifact["owner"] in ("local", "gpfs")', 'True'),
}


NATIVE_MUTANTS = {
    "native directory identity": ('before["sha256"] == node["artifact"]', 'True'),
    "native directory recheck": ('directory_identity(artifact["locator"]) == before', 'True'),
    "native finite state": ('bool(jax.device_get(jax.numpy.all(jax.numpy.isfinite(leaf))))', 'True'),
    "native template": ('schema == reference and tree == expected_tree', 'True'),
    "native schema": ('e.digest(schema) == node["tensors"]', 'True'),
    "native parameters": ('count == node["parameters"]', 'True'),
    "native step": ('int(value) == node["step"]', 'True'),
    "native process gate": ('jax.process_count() == 1', 'True'),
    "native dataset binding": ('expected_metadata.get("dataset_manifest_sha256") == node["dataset"]', 'True'),
}


SCHEDULER_MUTANTS = {
    "scheduler exact job": ('ident == scheduler_id', 'True'),
    "scheduler exact request": ('name == expected_name', 'True'),
    "scheduler terminal state": ('state == "COMPLETED" and exit_code == "0:0"', 'exit_code == "0:0"'),
    "scheduler exit code": ('state == "COMPLETED" and exit_code == "0:0"', 'state == "COMPLETED"'),
    "scheduler provider": ('job["target"] == "marenostrum5"', 'True'),
    "scheduler dispatch binding": ('binding == expected', 'True'),
}


QUEUE_MUTANTS = {
    "benchmark digest": ('e.digest(manifest) == spec["benchmark"]', 'True'),
    "benchmark objective coverage": ('set(datasets) == set(spec["objectives"])', 'True'),
    "queue immutability": ('prior[:2] == (e.digest(payload), canonical(payload))', 'True'),
    "queue cancellation barrier": ('self._dispatch_state(db, request_id) == "QUEUED", "Bound evaluation', 'True, "Bound evaluation'),
    "queue budget debiting": ('available -= cost', 'pass'),
    "queue cumulative budget": ('available is None or cost > available', 'False'),
    "queue device geometry": ('job["devices"] % budget["devices_per_node"] != 0', 'False'),
    "queue TPU gate": ('target == Target.GOOGLE_TPU', 'False'),
    "queue staged benchmarks": ('not all(plan_route(Task.LARGE_EVAL, ds, capabilities, preferred=target).selected == target\n                         for ds in row["manifest"]["datasets"].values())', 'False'),
    "queue unreconciled budget": ('if unreconciled:', 'if False:'),
}


def run():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        dest = path / "services/training"
        dest.mkdir(parents=True)
        for name in ("evolution.py", "evolution_store.py", "artifact_catalog.py", "evolution_integrity.py", "evolution_orbax.py", "evolution_scheduler.py", "evolution_queue.py"):
            shutil.copyfile(ROOT / "services/training" / name, dest / name)
        router = path / "training/hpc"
        router.mkdir(parents=True)
        shutil.copyfile(ROOT / "training/hpc/compute_router.py", router / "compute_router.py")
        shutil.copytree(ROOT / "tests/evolution", path / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(path))

        def test():
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                                  cwd=path, env=env, capture_output=True, text=True, timeout=30)

        baseline = test()
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        count = re.search(r"Ran (\d+) tests?", baseline.stderr)
        if not count:
            raise RuntimeError("Missing baseline test count")
        survived = []
        total = 0
        for filename, mutants in (("evolution.py", MUTANTS), ("evolution_store.py", STORE_MUTANTS),
                                  ("evolution_integrity.py", INTEGRITY_MUTANTS),
                                  ("evolution_orbax.py", NATIVE_MUTANTS),
                                  ("evolution_scheduler.py", SCHEDULER_MUTANTS),
                                  ("evolution_queue.py", QUEUE_MUTANTS)):
            module = dest / filename
            source = module.read_text()
            for name, (old, new) in mutants.items():
                total += 1
                if source.count(old) != 1:
                    raise RuntimeError(f"Stale mutant: {name}")
                changed = source.replace(old, new)
                compile(changed, str(module), "exec")
                module.write_text(changed)
                try:
                    result = test()
                finally:
                    module.write_text(source)
                if result.returncode == 0:
                    survived.append(name)
                elif (not re.search(r"Ran " + count.group(1) + r" tests?\b", result.stderr)
                      or "Failed to import test module" in result.stderr):
                    raise RuntimeError(result.stderr)
                else:
                    print(f"KILLED: {name}")
        print(f"{total-len(survived)}/{total} killed")
        if survived:
            raise RuntimeError(f"Survived: {survived}")


if __name__ == "__main__":
    run()

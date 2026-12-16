"""Safety mutation harness for the dispatch and shared reservation boundary."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DISPATCH = "services/training/evolution_dispatch.py"
REGISTRY = "training/hpc/experiment_registry.py"
JOURNAL = "services/training/evolution_journal.py"
MUTANTS = {
    "external_bindings": (DISPATCH, 'db.execute("SELECT 1 FROM evolution_dispatches LIMIT 1").fetchone() is None', 'True'),
    "request_digest": (DISPATCH, 'e.digest(request) == request_id', 'True'),
    "full_state": (DISPATCH, 'node["kind"] == "full_state"', 'True'),
    "physical_owner": (DISPATCH, 'artifact["owner"] == "gpfs"', 'True'),
    "readiness_binding": (DISPATCH, 'readiness.plan_digest == plan.digest', 'True'),
    "routing": (DISPATCH, 'route.selected == target and route.requires_confirmation', 'True'),
    "confirmation": (DISPATCH, 'plan.digest == expected_plan_digest', 'True'),
    "claim_revalidation": (DISPATCH, 'self._plan(db, request_id) == plan', 'True'),
    "online_transaction": (DISPATCH, 'db.execute("SELECT remote_enabled FROM connectivity_policy WHERE id=1").fetchone()\n                      == (1,)', 'True'),
    "uncertain": (DISPATCH, 'db.execute("SELECT 1 FROM evolution_execution_claims WHERE target=? AND state=\'SUBMITTING\'",\n                                 (target.value,)).fetchone() is None', 'True'),
    "cumulative": (DISPATCH, 'used + units <= budget', 'True'),
    "receipt_provider": (DISPATCH, 'ref.provider == target.value', 'True'),
    "existing_evidence": (DISPATCH, 'db.execute("SELECT 1 FROM evolution_bundles WHERE request_id=?",\n                             (request_id,)).fetchone() is None', 'True'),
    "shared_training_budget": (REGISTRY, 'return cls._evaluation_used(db) + sum(', 'return sum('),
    "training_receipt": (REGISTRY, 'or self._evaluation_owns(db, ident)):', 'or False):'),
    "bundle_receipt": (JOURNAL, 'receipt == ("SUBMITTED", job["target"], bundle["report"]["job_id"])', 'True'),
}


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("services/training", "training/hpc", "tests/evolution", "tests/evolution_dispatch"):
            shutil.copytree(ROOT / directory, root / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
        # Lazy package setup mirrors the actual repo.
        shutil.copyfile(ROOT / "training/__init__.py", root / "training/__init__.py")
        sources = {path: (root / path).read_text() for path in {v[0] for v in MUTANTS.values()}}

        def test():
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                                   "-s", "tests/evolution_dispatch"], cwd=root,
                                  env=dict(os.environ, PYTHONPATH=str(root)),
                                  capture_output=True, text=True, timeout=30)

        baseline = test()
        if baseline.returncode or "Ran 25 tests" not in baseline.stderr:
            raise RuntimeError(baseline.stdout + baseline.stderr)
        for name, (path, old, new) in MUTANTS.items():
            source = sources[path]
            if old not in source:
                raise RuntimeError("Stale mutant: " + name)
            mutated = source.replace(old, new)
            compile(mutated, path, "exec")
            (root / path).write_text(mutated)
            try:
                result = test()
                if not result.returncode or "Ran 25 tests" not in result.stderr or "Failed to import" in result.stderr:
                    raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
                print("KILLED:", name, flush=True)
            finally:
                (root / path).write_text(source)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__ == "__main__":
    run()

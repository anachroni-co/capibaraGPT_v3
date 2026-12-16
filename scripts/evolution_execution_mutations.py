"""Safety mutation harness for terminal scheduler reconciliation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
S = "services/training/evolution_scheduler.py"
X = "services/training/evolution_execution.py"
J = "services/training/evolution_journal.py"
T = "training/hpc/experiment_registry.py"
MUTANTS = {
    "unique_row": (S, 'len(rows) == 1 and len(rows[0]) == fields', 'bool(rows) and len(rows[0]) == fields'),
    "job_id": (S, 'rows[0][0] == scheduler_id', 'True'),
    "request_name": (S, 'rows[0][1] == expected_name', 'True'),
    "terminal_only": (S, 'state in {"COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",', 'state in {"RUNNING", "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",'),
    "success_state": (X, 'accounting["state"] == "COMPLETED" and', 'True and'),
    "success_exit": (X, 'accounting["exit_code"] == "0:0"', 'True'),
    "device_geometry": (X, 'devices == request["devices"]', 'True'),
    "positive_elapsed": (X, '0 < seconds <= request["max_minutes"] * 60', '0 <= seconds <= request["max_minutes"] * 60'),
    "duration": (X, '0 < seconds <= request["max_minutes"] * 60', '0 < seconds'),
    "no_refund_overrun": (T, '+ cls._evaluation_observed(db)[2]', '+ 0'),
    "plan_digest": (X, 'e.digest(plan) == digest', 'True'),
    "known_receipt": (X, 'claim[4] == "SUBMITTING" or claim[5] == scheduler_id', 'True'),
    "atomic_revalidation": (X, '_claim(db, request_id) == claim', 'True'),
    "remote_policy": (X, 'db.execute("SELECT remote_enabled FROM connectivity_policy WHERE id=1").fetchone()\n                      == (1,)', 'True'),
    "duplicate_training_job": (X, 'db.execute("SELECT 1 FROM submissions WHERE job_id=?", (scheduler_id,)).fetchone()', 'False'),
    "immutable_observation": (X, 'prior == proof', 'True'),
    "approval_gate": (J, 'if decision == "approve":\n                require_completed(db, request_id)', 'if False:\n                require_completed(db, request_id)'),
    "ranking_gate": (J, '                require_completed(db, request_id)\n                protocols', '                protocols'),
    "tpu_gate": (X, 'claim[0] == "marenostrum5", "TPU scheduler verification not enabled"', 'True, "TPU scheduler verification not enabled"'),
}



def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("services/training", "training/hpc", "tests/evolution", "tests/evolution_dispatch", "tests/evolution_execution"):
            shutil.copytree(ROOT / directory, root / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
        # Lazy package setup mirrors the actual repo.
        shutil.copyfile(ROOT / "training/__init__.py", root / "training/__init__.py")
        sources = {path: (root / path).read_text() for path in {v[0] for v in MUTANTS.values()}}

        def test():
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                                   "-s", "tests/evolution_execution"], cwd=root,
                                  env=dict(os.environ, PYTHONPATH=str(root)),
                                  capture_output=True, text=True, timeout=30)

        baseline = test()
        if baseline.returncode or "Ran 18 tests" not in baseline.stderr:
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
                if not result.returncode or "Ran 18 tests" not in result.stderr or "Failed to import" in result.stderr:
                    raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
                print("KILLED:", name, flush=True)
            finally:
                (root / path).write_text(source)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__ == "__main__":
    run()

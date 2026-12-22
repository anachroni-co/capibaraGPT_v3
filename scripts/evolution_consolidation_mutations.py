"""Mutation checks for reviewed migration, queue and compatibility boundaries."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
M = "services/training/evolution_migration.py"
Q = "services/training/evolution_queue.py"
D = "services/training/evolution_dispatch.py"
R = "services/training/evolution_registry.py"
B = "services/training/budget_view.py"
T = "training/hpc/experiment_registry.py"
S = "services/training/evolution_scheduler.py"
MUTANTS = {
    "review_digest": (M, 'e.digest(plan) == reviewed_digest', 'True'),
    "extra_snapshot": (M, 'set(snapshots) == {n["snapshot"] for n in nodes.values()}', 'True'),
    "offline_copy": (M, 'INSERT OR REPLACE INTO connectivity_policy VALUES (1,0)', 'INSERT OR REPLACE INTO connectivity_policy VALUES (1,1)'),
    "ranking_digest": (M, 'e.digest(json.loads(raw)) == ident, "Legacy ranking digest mismatch"', 'True, "Legacy ranking digest mismatch"'),
    "accounting_digest": (M, 'e.digest(proof) == ident and receipt in reports and binding_id in bindings', 'receipt in reports and binding_id in bindings'),
    "legacy_schema": (R, 'not columns or columns == {"id", "artifact", "descriptor", "snapshot"}', 'True'),
    "queue_manifest": (Q, 'e.digest(manifest) == spec["benchmark"]', 'True'),
    "queue_cancel": (Q, 'not row[2], "Cancelled evaluation request"', 'True, "Cancelled evaluation request"'),
    "cancel_claim": (Q, 'self._dispatch_state(db, request_id) == "QUEUED", "Bound evaluation cannot be cancelled locally"', 'True, "Bound evaluation cannot be cancelled locally"'),
    "queue_digest": (Q, 'e.digest(payload) == ident and e.digest(job) == request_id', 'e.digest(job) == request_id'),
    "all_datasets": (D, 'for dataset in data["manifest"]["datasets"].values():', 'for dataset in list(data["manifest"]["datasets"].values())[:1]:'),
    "uncertain_forecast": (Q, 'if unreconciled or uncertain:', 'if unreconciled:'),
    "historical_evidence": (D, 'cls.queue_state(db, request_id) != "LEGACY_EVIDENCE"', 'True'),
    "legacy_training_budget": (T, 'if self._legacy_evaluation_count(db):', 'if False:'),
    "legacy_budget_projection": (B, 'and not missing and not unaccounted_evaluations else None', 'and not missing else None'),
    "scheduler_name": (S, 'rows[0][1] == expected_name', 'True'),
}


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("services/training","training/hpc","tests/evolution",
                          "tests/evolution_monitor","tests/evolution_dispatch","tests/evolution_consolidation"):
            shutil.copytree(ROOT / directory,root / directory,ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("services/__init__.py","training/__init__.py"):
            shutil.copyfile(ROOT/path,root/path)
        sources = {path:(root/path).read_text() for path,_,_ in MUTANTS.values()}

        def test():
            return subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests/evolution_consolidation"],
                                  cwd=root,env=dict(os.environ,PYTHONPATH=str(root)),
                                  capture_output=True,text=True,timeout=60)

        base=test()
        if base.returncode or "Ran 19 tests" not in base.stderr:
            raise RuntimeError(base.stderr)
        for name,(path,old,new) in MUTANTS.items():
            source=sources[path]
            if old not in source:
                raise RuntimeError("Stale mutant: "+name)
            code=source.replace(old,new)
            compile(code,path,"exec")
            try:
                (root/path).write_text(code)
                result=test()
            finally:
                (root/path).write_text(source)
            if not result.returncode or "Ran 19 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: "+name+"\n"+result.stderr)
            print("KILLED:",name,flush=True)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__=="__main__":
    run()

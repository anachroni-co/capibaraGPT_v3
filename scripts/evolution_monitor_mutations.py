"""Targeted mutation gates for the existing monitor integration."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "confirmed_attempt": ("evolution_monitor.py",
                          'e.require(job is not None and bool(job[0]), "Confirmed attempt required")', "pass"),
    "catalog": ("evolution_monitor.py",
                'e.require(artifact is not None, "Artifact not catalogued")', "pass"),
    "immutable_review": ("evolution_monitor.py",
                         'e.require(prior[0] == payload, "Conflicting reviewed descriptor")', "pass"),
    "managed_runtime": ("evolution_monitor.py",
                        'if not runtime or runtime["schema_version"] != "1.1":', "if False:"),
    "pinned_source": ("evolution_monitor.py",
                       'if runtime["source"]["worktree_clean"] is not True or runtime["source"]["sha"] is None:',
                       "if False:"),
    "snapshot_digest": ("evolution_monitor.py",
                        'manifest == envelope["manifest"] and e.digest(manifest) == envelope["sha256"]',
                        'manifest == envelope["manifest"]'),
    "recovery_kind": ("evolution_monitor.py",
                      'record["operation"] == "resume" and record["kind"] == "full_state"', "True"),
    "recovery_source": ("evolution_monitor.py",
                        '(experiment, attempt["parent_number"], attempt["checkpoint_step"], "full_state")',
                        '(parent["experiment"], parent["attempt"], parent["step"], parent["kind"])'),
    "plan": ("evolution_monitor.py", "evaluation=self.evaluation", "evaluation=None"),
    "promotion": ("evolution_monitor.py", '"promotion_authorized": False', '"promotion_authorized": True'),
    "submission": ("evolution_monitor.py", '"submission_authorized": False', '"submission_authorized": True'),
    "marker_certification": ("registry_export_v2.py", '"restore_verified":False,"sha256":None',
                             '"restore_verified":True,"sha256":None'),
    "factory": ("app.py", "evolution_monitor=monitor", "evolution_monitor=None"),
    "monitor_hook": ("api.py", "if evolution_monitor is not None:\n            try:\n                result",
                     "if False:\n            try:\n                result"),
}


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("services/training", "training/hpc", "tests/evolution_monitor"):
            shutil.copytree(ROOT / directory, root / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("services/__init__.py", "training/__init__.py"):
            shutil.copyfile(ROOT / path, root / path)

        def test():
            return subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/evolution_monitor"],
                cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                capture_output=True, text=True, timeout=60)

        baseline = test()
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name, (module, old, new) in MUTANTS.items():
            path = root / "services/training" / module
            source = path.read_text()
            if source.count(old) != 1:
                raise RuntimeError("Stale or ambiguous mutant: " + name)
            mutated = source.replace(old, new)
            compile(mutated, str(path), "exec")
            try:
                path.write_text(mutated)
                result = test()
            finally:
                path.write_text(source)
            if (not result.returncode or "Ran 26 tests" not in result.stderr
                    or "Failed to import" in result.stderr or "FAIL:" not in result.stderr):
                raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
            print("KILLED:", name, flush=True)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__ == "__main__":
    run()

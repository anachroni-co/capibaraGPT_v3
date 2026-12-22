"""Targeted controller boundary mutations in an isolated source copy."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "authentication": ("api.py", "dependencies=[Depends(require_token(token))]", "dependencies=[]"),
    "factory_database": ("app.py", "evolution_view=EvolutionView(store.path)", "evolution_view=None"),
    "explicit_fields": ("evolution_view.py", 'e.fields(payload, "protocol selected_bundles")', "pass"),
    "bounded_selection": ("evolution_view.py", "len(selected) <= 100", "len(selected) <= 2000"),
    "selected_evidence": ("evolution_view.py", "rank_registered(self.registry.path, spec, selected)",
                          "rank_registered(self.registry.path, spec, {})"),
    "visible_protocols": ("evolution_view.py", "for ident in sorted(visible_protocols)", "for ident in sorted(protocols)"),
    "promotion": ("evolution_view.py", '"promotion_authorized": False', '"promotion_authorized": True'),
    "submission": ("evolution_view.py", '"submission_authorized": False', '"submission_authorized": True'),
    "redacted_error": ("api.py", 'except (sqlite3.Error, KeyError, TypeError):\n            raise HTTPException(503, "Evolution ranking unavailable")',
                       'except (sqlite3.Error, KeyError, TypeError) as exc:\n            raise HTTPException(503, str(exc))'),
}


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for directory in ("services/training", "training/hpc", "tests/evolution", "tests/evolution_evidence",
                          "tests/evolution_journal", "tests/evolution_api"):
            shutil.copytree(ROOT / directory, root / directory,
                            ignore=shutil.ignore_patterns("__pycache__"))
        for path in ("services/__init__.py", "training/__init__.py"):
            shutil.copyfile(ROOT / path, root / path)
        def test():
            return subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/evolution_api"],
                cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                capture_output=True, text=True, timeout=60)
        baseline = test()
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name, (module, old, new) in MUTANTS.items():
            path = root / "services/training" / module
            source = path.read_text()
            if old not in source:
                raise RuntimeError("Stale mutant: " + name)
            mutated = source.replace(old, new)
            compile(mutated, str(path), "exec")
            try:
                path.write_text(mutated)
                result = test()
            finally:
                path.write_text(source)
            if (not result.returncode or "Ran 12 tests" not in result.stderr
                    or "Failed to import" in result.stderr or "FAIL:" not in result.stderr):
                raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
            print("KILLED:", name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__ == "__main__":
    run()

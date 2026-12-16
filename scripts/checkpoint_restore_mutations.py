"""Deterministic restore contract mutations; no ML dependencies."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "step": ("int(state.step) != expected_step", "False"),
    "finite claim": ('"finite_verified": False', '"finite_verified": True'),
    "preflight": ('raise ValueError("Directory manifest mismatch")', 'pass'),
    "postflight": ('raise ValueError("Directory changed during restore")', 'pass'),
    "budget": ('if total > max_bytes:', 'if False:'),
    "symlink": ('path.is_symlink() or not path.is_file()', 'not path.is_file()'),
}

def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "services/training"
        dest.mkdir(parents=True)
        for name in ("artifact_catalog.py", "checkpoint_integrity.py", "evolution_restore.py"):
            shutil.copyfile(ROOT / "services/training" / name, dest / name)
        shutil.copytree(ROOT / "tests/checkpoint_restore", root / "tests",
                        ignore=shutil.ignore_patterns("__pycache__"))
        module = dest / "evolution_restore.py"
        source = module.read_text()
        def test(code):
            compile(code, str(module), "exec")
            module.write_text(code)
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                                  cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                                  capture_output=True, text=True, timeout=30)
        baseline = test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name, (old, new) in MUTANTS.items():
            if source.count(old) != 1:
                raise RuntimeError("Stale mutant: " + name)
            result = test(source.replace(old, new))
            if not result.returncode or "Ran 8 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
            print("KILLED:", name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")

if __name__ == "__main__":
    run()

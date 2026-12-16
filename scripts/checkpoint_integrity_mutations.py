"""Targeted integrity mutations, isolated from the working tree."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = {
    "digest": ("h.hexdigest() != digest", "False"),
    "budget": ('entry["size_bytes"] <= max_bytes', 'entry["size_bytes"] <= max_bytes + 1'),
    "owner": ('entry["owner"] != owner', 'False'),
    "restore claim": ('"restore_verified": False', '"restore_verified": True'),
    "finite claim": ('"finite_verified": False', '"finite_verified": True'),
}

def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "services/training"
        dest.mkdir(parents=True)
        for name in ("artifact_catalog.py", "checkpoint_integrity.py"):
            shutil.copyfile(ROOT / "services/training" / name, dest / name)
        shutil.copytree(ROOT / "tests/checkpoint_integrity", root / "tests",
                        ignore=shutil.ignore_patterns("__pycache__"))
        module = dest / "checkpoint_integrity.py"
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
            if not result.returncode or "Ran 6 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: " + name + "\n" + result.stderr)
            print("KILLED:", name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")

if __name__ == "__main__":
    run()

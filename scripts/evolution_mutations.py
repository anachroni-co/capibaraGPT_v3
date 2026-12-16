"""Small deterministic safety mutation suite; no dependency downloads."""
import os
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


def run():
    source = (ROOT / "services/training/evolution.py").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        dest = path / "services/training"
        dest.mkdir(parents=True)
        module = dest / "evolution.py"
        shutil.copytree(ROOT / "tests/evolution", path / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(path))

        def test(code):
            compile(code, str(module), "exec")
            module.write_text(code)
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                                  cwd=path, env=env, capture_output=True, text=True, timeout=30)

        baseline = test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        survived = []
        for name, (old, new) in MUTANTS.items():
            if source.count(old) != 1:
                raise RuntimeError(f"Stale mutant: {name}")
            result = test(source.replace(old, new))
            # A changed assertion or unexpected exception indicates rejection behavior changed;
            # compilation or test discovery failures never count as a killed mutant.
            if result.returncode == 0:
                survived.append(name)
            elif "Ran 15 tests" not in result.stderr or "Failed to import test module" in result.stderr:
                raise RuntimeError(result.stderr)
            else:
                print(f"KILLED: {name}")
        print(f"{len(MUTANTS)-len(survived)}/{len(MUTANTS)} killed")
        if survived:
            raise RuntimeError(f"Survived: {survived}")


if __name__ == "__main__":
    run()

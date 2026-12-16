"""Targeted numeric mutations in isolated temporary source tree."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MUTANTS={
    "nan gate": ('p["nan"] == 0 and p["inf"] == 0','p["inf"] == 0'),
    "inf gate": ('p["nan"] == 0 and p["inf"] == 0','p["nan"] == 0'),
    "dtype": (' or str(a.dtype) != spec["dtype"]',''),
    "shape": ('list(a.shape) != spec["shape"] or ',''),
    "budget": ('if total > max_elements:', 'if False:'),
    "short iterator": ('if count != a.size:', 'if False:'),
    "inventory": ('set(tensors) != set(expected)', 'False'),
}
def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dest=root/"services/training"
        dest.mkdir(parents=True)
        for name in ("evolution.py","evolution_numeric.py"):
            shutil.copyfile(ROOT/"services/training"/name,dest/name)
        shutil.copytree(ROOT/"tests/checkpoint_numeric",root/"tests",ignore=shutil.ignore_patterns("__pycache__"))
        module=dest/"evolution_numeric.py"
        source=module.read_text()
        def test(code):
            compile(code,str(module),"exec")
            module.write_text(code)
            return subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests"],cwd=root,
                env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True,timeout=30)
        baseline=test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name,(old,new) in MUTANTS.items():
            if old not in source:
                raise RuntimeError("Stale mutant: "+name)
            result=test(source.replace(old,new,1))
            if not result.returncode or "Ran 8 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: "+name+"\n"+result.stderr)
            print("KILLED:",name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")
if __name__=="__main__":
    run()

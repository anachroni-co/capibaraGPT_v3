"""Targeted runtime evidence mutations."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
MUTANTS={
 "approval": ("e.digest(entry) in trusted_bundles","True"),
 "artifact": ('receipt["artifact"] == node["artifact"]',"True"),
 "step": ('restore["step"] == node["step"]',"True"),
 "restore": ('restore["restore_verified"] is True',"True"),
 "schema": ('numeric["schema"] == node["tensors"]',"True"),
 "numeric gate": ('numeric["finite_verified"] is finite',"True"),
 "report gate": ('report["finite_ok"] is finite',"True"),
 "count": ('total == numeric["elements"]',"True"),
}
def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dest=root/"services/training"
        dest.mkdir(parents=True)
        for name in ("evolution.py","evolution_evidence.py"):
            shutil.copyfile(ROOT/"services/training"/name,dest/name)
        for name in ("evolution","evolution_evidence"):
            shutil.copytree(ROOT/"tests"/name,root/"tests"/name,ignore=shutil.ignore_patterns("__pycache__"))
        module=dest/"evolution_evidence.py"
        source=module.read_text()
        def test(code):
            compile(code,str(module),"exec")
            module.write_text(code)
            return subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests/evolution_evidence"],cwd=root,
                env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True,timeout=30)
        baseline=test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name,(old,new) in MUTANTS.items():
            if source.count(old)!=1:
                raise RuntimeError("Stale mutant: "+name)
            result=test(source.replace(old,new))
            if not result.returncode or "Ran 9 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: "+name+"\n"+result.stderr)
            print("KILLED:",name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")
if __name__=="__main__":
    run()

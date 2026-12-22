"""Targeted journal mutations."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
MUTANTS={
 "review": ('item["sha256"] == reviewed_digest',"True"),
 "creation": ('e.require(allow_create, "No matching remote evolution export")',"pass"),
 "readback": ('e.require(commit is not None, "Evolution publication not verified")',"commit = commit or 'a'*40"),
 "privacy": ('"decisions":decisions','"decisions":decisions,"job_id":report["job_id"]'),
 "history": ('"decisions":decisions','"decisions":decisions[:1]'),
}
def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dest=root/"services/training"
        dest.mkdir(parents=True)
        for name in ("evolution.py","artifact_catalog.py","evolution_registry.py","evolution_evidence.py","evolution_journal.py","evolution_export.py"):
            shutil.copyfile(ROOT/"services/training"/name,dest/name)
        for name in ("evolution","evolution_evidence","evolution_journal","evolution_export"):
            shutil.copytree(ROOT/"tests"/name,root/"tests"/name,ignore=shutil.ignore_patterns("__pycache__"))
        module=dest/"evolution_export.py"
        source=module.read_text()
        def test(code):
            compile(code,str(module),"exec")
            module.write_text(code)
            return subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests/evolution_export"],cwd=root,
                env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True,timeout=30)
        baseline=test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name,(old,new) in MUTANTS.items():
            if old not in source:
                raise RuntimeError("Stale mutant: "+name)
            result=test(source.replace(old,new))
            if not result.returncode or "Ran 7 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: "+name+"\n"+result.stderr)
            print("KILLED:",name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")
if __name__=="__main__":
    run()

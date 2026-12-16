"""Targeted journal mutations."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
MUTANTS={
 "request": ("row is not None, \"Request not registered\"","True, \"Request not registered\""),
 "receipt": ("verify_bundle(node, spec, bundle, {e.digest(bundle)})","pass"),
 "replay": ("return ident, False","return ident, True"),
 "revocation": ("AND d.decision='approve'","AND d.decision IN ('approve','revoke')"),
 "duplicate": ("not prior or prior[0] != decision","True"),
 "tamper": ('e.digest(bundle) == ident','True'),
}
def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        dest=root/"services/training"
        dest.mkdir(parents=True)
        for name in ("evolution.py","artifact_catalog.py","evolution_registry.py","evolution_evidence.py","evolution_journal.py"):
            shutil.copyfile(ROOT/"services/training"/name,dest/name)
        for name in ("evolution","evolution_evidence","evolution_journal"):
            shutil.copytree(ROOT/"tests"/name,root/"tests"/name,ignore=shutil.ignore_patterns("__pycache__"))
        module=dest/"evolution_journal.py"
        source=module.read_text()
        def test(code):
            compile(code,str(module),"exec")
            module.write_text(code)
            return subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests/evolution_journal"],cwd=root,
                env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True,timeout=30)
        baseline=test(source)
        if baseline.returncode:
            raise RuntimeError(baseline.stderr)
        for name,(old,new) in MUTANTS.items():
            if old not in source:
                raise RuntimeError("Stale mutant: "+name)
            result=test(source.replace(old,new))
            if not result.returncode or "Ran 8 tests" not in result.stderr or "Failed to import" in result.stderr:
                raise RuntimeError("Survived or invalid: "+name+"\n"+result.stderr)
            print("KILLED:",name)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")
if __name__=="__main__":
    run()

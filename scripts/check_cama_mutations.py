"""Run each deliberate mutation in a fresh temporary copy; never edit checkout."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MUTATIONS=[
    ("cost(mid,bits)<=budget_bytes","cost(mid,bits)<budget_bytes"),
    ("cost(min_window,bits)>budget_bytes","cost(min_window,bits)>=budget_bytes"),
    ("lo<target_window and not allow_sliding","lo<target_window and allow_sliding"),
    ("if not prefer_context: return candidate","if prefer_context: return candidate"),
    ("key=lambda p:p.capacity","key=lambda p:-p.capacity"),
    ("cost(lo,bits))","cost(lo,bits)+1)"),
]
def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"models").mkdir()
        (root/"tests").mkdir()
        source=root/"models/cama_policy.py"
        original=(ROOT/"models/cama_policy.py").read_text()
        shutil.copy(ROOT/"tests/unit/test_cama_policy.py",root/"tests/test_cama_policy.py")
        def run():
            shutil.rmtree(root/"models/__pycache__",ignore_errors=True)
            return subprocess.run([sys.executable,"-m","pytest","-q","tests"],cwd=root,timeout=60).returncode
        source.write_text(original)
        if run()!=0: raise SystemExit("Baseline failed")
        killed=0
        for old,new in MUTATIONS:
            if original.count(old)!=1: raise SystemExit(f"Mutation anchor changed: {old}")
            source.write_text(original.replace(old,new,1))
            status=run()
            if status not in (0,1): raise SystemExit(f"Invalid test execution: {status}")
            killed+=status==1
            print(f"{'KILLED' if status==1 else 'SURVIVED'}: {old} -> {new}",flush=True)
        print(f"Directed mutation score: {killed}/{len(MUTATIONS)}")
        return int(killed!=len(MUTATIONS))
if __name__=="__main__":
    sys.exit(main())

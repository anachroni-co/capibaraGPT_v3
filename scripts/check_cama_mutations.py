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
CODEC_MUTATIONS=[
    ('127 if bits == 8 else 7','126 if bits == 8 else 6'),
    ('constant_values=8','constant_values=0'),
    ('<< 4','<< 3'),
    ('q & 15','q & 7'),
    ('astype(jnp.int32)-8','astype(jnp.int32)-7'),
    ('peak/limit','peak/(limit+1)'),
]
SCAN_MUTATIONS=[
    ("jnp.exp(d[..., None] * A)","jnp.exp(-d[..., None] * A)"),
    ("(d[..., None] * b[..., None, :])","b[..., None, :]"),
    ("(m & r)","(m & ~r)"),
    ("a, 1.)","a, 0.)"),
    ("q, 0.)","q, 1.)"),
    ("state = a * state + q","state = a * state - q"),
    ("b * q + r","a * r + q"),
]
ATTENTION_MUTATIONS=[
    ("scores*scale","scores"),
    ("jnp.maximum(m,jnp.max(scores,axis=-1))","jnp.minimum(m,jnp.max(scores,axis=-1))"),
    ("alpha=jnp.exp(m-safe)","alpha=jnp.ones_like(m)"),
    ("z*alpha+jnp.sum(w,axis=-1)","z+jnp.sum(w,axis=-1)"),
    ("out*alpha[...,None]","out"),
    ("scores*scale,-jnp.inf","scores*scale,100."),
    ("jnp.exp(scores-safe[...,None]),0.","jnp.exp(scores-safe[...,None]),1."),
    ("jnp.where(z>0,z,1.)","jnp.ones_like(z)"),
]
def check(module,test,mutations,dependencies=()):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"models").mkdir()
        (root/"tests").mkdir()
        for dep in dependencies:
            shutil.copy(ROOT/"models"/dep,root/"models"/dep)
        source=root/"models"/module
        original=(ROOT/"models"/module).read_text()
        shutil.copy(ROOT/"tests/unit"/test,root/"tests"/test)
        def run():
            shutil.rmtree(root/"models/__pycache__",ignore_errors=True)
            return subprocess.run([sys.executable,"-m","pytest","-q","tests"],cwd=root,timeout=60).returncode
        source.write_text(original)
        if run()!=0: raise SystemExit("Baseline failed")
        killed=0
        for old,new in mutations:
            if original.count(old)!=1: raise SystemExit(f"Mutation anchor changed: {old}")
            source.write_text(original.replace(old,new,1))
            status=run()
            if status not in (0,1): raise SystemExit(f"Invalid test execution: {status}")
            killed+=status==1
            print(f"{'KILLED' if status==1 else 'SURVIVED'}: {old} -> {new}",flush=True)
        print(f"Directed mutation score: {killed}/{len(mutations)}")
        return int(killed!=len(mutations))
def main():
    a=check("cama_policy.py","test_cama_policy.py",MUTATIONS)
    b=check("cache_quantization.py","test_cache_codec_contract.py",CODEC_MUTATIONS)
    c=check("selective_scan.py","test_scan_contract.py",SCAN_MUTATIONS)
    d=check("quantized_attention.py","test_block_attention_numpy.py",ATTENTION_MUTATIONS,("cache_quantization.py",))
    return a or b or c or d

if __name__=="__main__":
    sys.exit(main())

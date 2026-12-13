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
RUNTIME_MUTATIONS=[
    ("if keep>start and not allow_eviction:","if False:"),
    ("if requant and not allow_requantization:","if False:"),
    ("self.requantizations>=max_requantizations","self.requantizations>max_requantizations"),
    ("fixed+kv+old+reserve_bytes>peak_budget_bytes","fixed+kv+reserve_bytes>peak_budget_bytes"),
    ("self.position+=1","self.position+=2"),
    ("self.requantizations+=int(requant)","self.requantizations+=0"),
    ("new.append(state)","new.append(layer.init_state(self.batch))"),
    ("src=positions%self.capacity if self.sliding else positions","src=(positions+1)%self.capacity if self.sliding else positions"),
]
CHECKPOINT_MUTATIONS=[
    ('_digest(root/name)!=e["sha256"]','False'),
    ('m["version"]!=1','False'),
    ('e["file"]!=name','False'),
    ('c.dtype!=(np.uint8 if bits==4 else np.int8)','False'),
    ('np.any(s<=0)','False'),
    ('not np.isfinite(s).all()','False'),
    ('if path[-1] in tree:','if False:'),
    ('or "/" in k for k in path','for k in path'),
    ('if not params:','if False:'),
]
MATMUL_MUTATIONS=[
    ("c&15","c&7"),
    ("c>>4","c>>3"),
    ("u.astype(np.int16)-8","u.astype(np.int16)-7"),
    ("*weight.scales[i:end,j]",""),
    ("out[:,start:start+width]+=","out[:,start:start+width]="),
    ("out+=b","out-=b"),
    ("if b.shape!=(cols,):","if False:"),
    ("weight.codes.dtype!=(np.uint8 if bits==4 else np.int8)","False"),
    ("width=min(g,cols-start)","width=g"),
]
MAMBA_MUTATIONS=[
    ("self.a=-np.exp","self.a=np.exp"),
    ("window*self.conv","window*self.conv[::-1]"),
    ("(valid&reset)","reset"),
    ("window[:,1:,:]","window[:,:-1,:]"),
    ("conv=silu(np.where(valid[:,None],conv,0.))","conv=np.where(valid[:,None],conv,0.)"),
    ("dt=np.logaddexp(np.float32(0),self.project(raw,self.projections[2]))","dt=self.project(raw,self.projections[2])"),
    ("(y+conv*self.skip)*silu(z)","(y+conv*self.skip)"),
    ("y+conv*self.skip","y"),
    ("self.projections[3])+x","self.projections[3])-x"),
]
TRAINER_MUTATIONS=[
    ("mask.sum(), 1.0","mask.size, 1.0"),
    ("label_lp, 0).sum()","label_lp, label_lp).sum()"),
    ("token_ids_ext[:, 1: T + 1]","token_ids_ext[:, :T]"),
    ("(i + 1) * leap_k","i * leap_k"),
    ("ntp_loss + lmtp_weight * lmtp_loss","ntp_loss + lmtp_loss"),
    ('"freeze": optax.set_to_zero()','"freeze": _make_optimizer(cfg, cfg.warmup_steps)'),
    ('return "heads" in','return "backbone" in'),
]
ARM_MUTATIONS=[
    ('("asimd",1)','("asimd",3)'),
    ('("asimddp",20)','("asimddp",21)'),
    ('("sve",22)','("sve",23)'),
    ('("sve2",1)','("sve2",2)'),
    ('("i8mm",13)','("i8mm",12)'),
    ('("bf16",14)','("bf16",15)'),
    ('sve and "sve2" in features','"sve2" in features'),
    ('set.intersection(*rows)','set.union(*rows)'),
    ('result & 0xffff','result'),
    ('and platform.system()=="Linux"',''),
]
def check(module,test,mutations,dependencies=(),package="models"):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"models").mkdir()
        (root/"tests").mkdir()
        for dep in dependencies:
            shutil.copy(ROOT/"models"/dep,root/"models"/dep)
        (root/package).mkdir(exist_ok=True)
        source=root/package/module
        original=(ROOT/package/module).read_text()
        shutil.copy(ROOT/"tests/unit"/test,root/"tests"/test)
        def run():
            shutil.rmtree(root/package/"__pycache__",ignore_errors=True)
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
    e=check("quantized_runtime.py","test_quantized_runtime.py",RUNTIME_MUTATIONS,(
        "quantized_checkpoint.py","quantized_dense.py","quantized_mamba.py",
        "quantized_transformer.py","weight_quantization.py","quantized_matmul.py",
        "cpu_scan.py","cache_quantization.py","quantized_attention.py",
        "cama_policy.py","cama_validation.py","quantization_sensitivity.py"))
    f=check("quantized_checkpoint.py","test_quantized_checkpoint.py",CHECKPOINT_MUTATIONS,(
        "weight_quantization.py","quantized_matmul.py","quantization_sensitivity.py"))
    g=check("quantized_matmul.py","test_quantized_matmul.py",MATMUL_MUTATIONS,("weight_quantization.py",))
    h=check("quantized_mamba.py","test_quantized_mamba.py",MAMBA_MUTATIONS,(
        "quantized_dense.py","quantized_matmul.py","weight_quantization.py","cpu_scan.py"))
    i=check("lmtp_flax_trainer.py","test_lmtp_trainer_contract.py",TRAINER_MUTATIONS,package="training")
    j=check("cpu_scan.py","test_arm_capability_contract.py",ARM_MUTATIONS)
    return a or b or c or d or e or f or g or h or i or j

if __name__=="__main__":
    sys.exit(main())

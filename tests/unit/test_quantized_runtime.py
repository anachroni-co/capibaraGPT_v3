import numpy as np
import pytest
from models.quantized_runtime import QuantizedHybridRuntime
from models.quantized_checkpoint import save_checkpoint,load_checkpoint

@pytest.mark.parametrize("backend",["numpy","litert","precompiled"])
@pytest.mark.parametrize("tied",[True,False])
@pytest.mark.parametrize("bits",[4,8])
def test_runtime(tmp_path,tied,bits,backend):
    kwargs={}
    if backend=='litert':
        pytest.importorskip('tensorflow')
        from models.litert_dense_backend import LiteRTDenseBackend
        kwargs['dense_backend']=LiteRTDenseBackend(row_block=8)
    rng=np.random.default_rng(42)
    h,d,n,k,v=8,16,3,4,32
    def w(*s): return rng.normal(0,.1,s).astype(np.float32)
    def norm(): return {"scale":np.ones(h,np.float32)}
    def dense(i,o): return {"kernel":w(i,o)}
    p={"embed":{"embedding":w(v,h)},"norm":norm(),
       "mamba_0":{"FlaxRMSNorm_0":norm(),"conv_w":w(k,1,d),"conv_b":w(d),"A_log":w(d,n),"D":w(d),
       "Dense_0":dense(h,2*d),"Dense_1":dense(d,2*n+1),"Dense_2":{"kernel":w(1,d),"bias":w(d)},"Dense_3":dense(d,h)},
       "transformer_1":{"FlaxSlimAttention_0":{"FlaxRMSNorm_0":norm(),"Dense_0":dense(h,h),"Dense_1":dense(h,4),"Dense_2":dense(h,4),"Dense_3":dense(h,h)},
       "FlaxSlimMLP_0":{"FlaxRMSNorm_0":norm(),"Dense_0":dense(h,16),"Dense_1":dense(h,16),"Dense_2":dense(16,h)}}}
    if not tied: p["lm_head"]=dense(h,v)
    c=dict(hidden_size=h,vocab_size=v,num_layers=2,max_seq_len=8,ssm_layers=[0],num_heads=2,num_kv_heads=1,mamba_d_state=n,mamba_d_conv=k,tie_embeddings=tied)
    root=save_checkpoint(tmp_path/"bundle",p,model_config=c,source_revision="test",group_size=8,default_bits=bits)
    if backend=="precompiled":
        tf=pytest.importorskip("tensorflow")
        from models.litert_deployment import export_bundle,load_runtime
        bundle=export_bundle(tmp_path/"deployment",root,row_block=8)
        a=load_runtime(bundle,root,capacity=3,sliding=True,interpreter_factory=tf.lite.Interpreter)
    else:
        a=QuantizedHybridRuntime.from_checkpoint(root,capacity=3,sliding=True,**kwargs)
    b=QuantizedHybridRuntime(load_checkpoint(root)[0],c,capacity=3,sliding=True)
    ids=np.array([[1,2,3,4,5]])
    np.testing.assert_allclose(a.prefill(ids),b.prefill(ids),rtol=2e-5,atol=2e-6)
    assert a.logical_bytes()["parameters"]<b.logical_bytes()["parameters"]
    assert a.logical_bytes()["cache"]==b.logical_bytes()["cache"]
    a.reset(); b.reset()
    np.testing.assert_array_equal(a.generate(ids,3),b.generate(ids,3))
    assert a.position==7
    with pytest.raises(ValueError): a.prefill(np.array([[1,2]]))
    assert a.position==7

    old=a.states[0]
    cost=a.logical_bytes()
    budget=cost["parameters"]+sum(x.nbytes for x in old)+sum(x.nbytes//3 for x in a.states[1][:2])*2
    policy=a.plan_memory(budget,target_window=3,allow_sliding=True,allow_eviction=True)
    assert policy.capacity==2
    with pytest.raises(ValueError,match="consent"):
        a.apply_memory_policy(policy)
    a.apply_memory_policy(policy,allow_eviction=True)
    assert a.states[0] is old
    assert a.position==7
    assert a.logical_bytes()["parameters"]+a.logical_bytes()["cache"]==budget
    assert a.step(np.array([1])).shape==(1,v)

    from models.cama_policy import MemoryPolicy
    from models.cache_quantization import dequantize
    a.reset()
    a.apply_memory_policy(MemoryPolicy(3,0,True,0))
    a.prefill(ids)
    old=a.states[0]
    original=a.states[1]
    fixed,kv=a._memory_cost(3,8)
    policy=a.plan_memory(fixed+kv,target_window=3,allow_sliding=True,allowed_bits=(0,8,4),allow_requantization=True)
    assert policy.bits==8 and policy.capacity==3
    with pytest.raises(ValueError,match='peak budget'):
        a.apply_memory_policy(policy,allow_requantization=True,peak_budget_bytes=fixed+kv)
    assert a.states[1] is original
    with pytest.raises(ValueError,match="consent"):
        a.apply_memory_policy(policy)
    assert a.states[1] is original
    a.apply_memory_policy(policy,allow_requantization=True,migration_block=1)
    assert a.states[0] is old and a.position==5
    for before,after in zip(original[:2],a.states[1][:2]):
        np.testing.assert_array_less(np.abs(before-dequantize(after,8,4,np.float32)),np.broadcast_to(after.scales/2+1e-6,before.shape))
    a.apply_memory_policy(MemoryPolicy(3,4,True,0),allow_requantization=True)
    packed=a.states[1]
    a.apply_memory_policy(MemoryPolicy(3,0,True,0))
    for before,after in zip(packed[:2],a.states[1][:2]):
        np.testing.assert_array_equal(dequantize(before,4,4,np.float32),after)
    assert a.states[0] is old and a.position==5
    assert np.isfinite(a.step(np.array([1]))).all()

    from models.cama_validation import evaluate
    a.reset()
    a.apply_memory_policy(MemoryPolicy(3,0,True,0))
    def migrate(runtime,position):
        if position in (1,3):
            runtime.apply_memory_policy(MemoryPolicy(3,8 if position==1 else 4,True,0),allow_requantization=True)
    report=evaluate(b,a,ids,migration=migrate)
    assert report["quality"]["tokens"]==4
    assert np.isfinite(list(report["quality"].values())).all()
    assert report["quality"]["kl"]>=0
    assert 0<=report["quality"]["top1_agreement"]<=1
    assert report["requantizations"]==2
    assert report["candidate_logical"]["cache"]<report["reference_logical"]["cache"]
    with pytest.raises(ValueError,match="limit"):
        a.apply_memory_policy(MemoryPolicy(3,8,True,0),allow_requantization=True)

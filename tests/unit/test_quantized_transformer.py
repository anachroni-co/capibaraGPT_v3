import numpy as np
import pytest
from models.quantized_transformer import QuantizedTransformer
from models.weight_quantization import quantize_weight,dequantize_weight

@pytest.mark.parametrize("cache_bits",[0,4,8])
@pytest.mark.parametrize("mode",["mha","gqa","mqa","mla"])
@pytest.mark.parametrize("bits",[4,8])
def test_transformer(mode,bits,cache_bits):
    rng=np.random.default_rng(42)
    h,H,D,I,R=16,4,4,24,6
    K={"mha":4,"gqa":2,"mqa":1,"mla":1}[mode]
    def w(*s): return rng.normal(0,.1,s).astype(np.float32)
    def norm(n): return {"scale":np.ones(n,np.float32)}
    def pair(i,o):
        p=quantize_weight(w(i,o),bits=bits,group_size=8)
        return {"kernel":dequantize_weight(p)},{"kernel":p}
    a,b={"FlaxRMSNorm_0":norm(h)},{"FlaxRMSNorm_0":norm(h)}
    if mode=="mla":
        for name,shape in {"kv_down":(h,R),"q_rope":(h,h),"k_rope":(h,D),"q_content":(h,h),"out":(h,h)}.items():
            a[name]=b[name]={"kernel":w(*shape)}
        for name,shape in {"key_up":(R,H,D),"value_up":(R,H,D)}.items():
            a[name]=b[name]=w(*shape)
        a["latent_norm"]=b["latent_norm"]=norm(R)
        name="FlaxLatentAttention_0"
    else:
        for i,shape in enumerate([(h,h),(h,K*D),(h,K*D),(h,h)]):
            a[f"Dense_{i}"],b[f"Dense_{i}"]=pair(*shape)
        name="FlaxSlimAttention_0"
    m,n={"FlaxRMSNorm_0":norm(h)},{"FlaxRMSNorm_0":norm(h)}
    for i,shape in enumerate([(h,I),(h,I),(I,h)]):
        m[f"Dense_{i}"],n[f"Dense_{i}"]=pair(*shape)
    kw=dict(hidden_size=h,num_heads=H,capacity=3,max_seq_len=8,sliding=True,cache_bits=cache_bits,block_size=2)
    kw.update(mla_rank=R) if mode=="mla" else kw.update(num_kv_heads=K)
    f,g=[QuantizedTransformer({name:u,"FlaxSlimMLP_0":v},**kw) for u,v in [(a,m),(b,n)]]
    s,t=f.init_state(2),g.init_state(2)
    for i in range(8):
        x=w(2,h)
        y,s=f.step(x,s)
        z,t=g.step(x,t)
        np.testing.assert_allclose(y,z,atol=2e-6,rtol=2e-5)
        for u,v in zip(s[:2],t[:2]):
            if cache_bits:
                np.testing.assert_array_equal(u.codes,v.codes)
                np.testing.assert_allclose(u.scales,v.scales,atol=2e-6,rtol=2e-5)
            else: np.testing.assert_allclose(u,v,atol=2e-6,rtol=2e-5)
        assert t[2]==i+1
    with pytest.raises(ValueError,match="overflow"): g.step(x,t)

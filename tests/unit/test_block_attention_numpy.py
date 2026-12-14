import numpy as np
import pytest
from models.cache_quantization import quantize,dequantize
from models.quantized_attention import block_attention

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("groups,rotary",[(4,False),(2,False),(1,False),(1,True)])
@pytest.mark.parametrize("block",[1,4,32])
def test_attention(bits,groups,rotary,block):
    rng=np.random.default_rng(42)
    def rand(*shape): return rng.normal(size=shape).astype(np.float32)
    q=rand(2,4,7)
    k=quantize(rand(2,groups,11,7),bits)
    v=quantize(rand(2,groups,11,5),bits)
    valid=np.array([[False]*11,[True,False]*5+[True]])
    keys=np.repeat(dequantize(k,bits,7,np.float32),4//groups,axis=1)
    values=np.repeat(dequantize(v,bits,5,np.float32),4//groups,axis=1)
    scores=np.einsum("bhd,bhtd->bht",q,keys)
    kwargs={}
    scale=7**-.5
    if rotary:
        rq=rand(2,4,4)
        rk=quantize(rand(2,groups,11,4),bits)
        scores+=np.einsum("bhd,bhtd->bht",rq,np.repeat(dequantize(rk,bits,4,np.float32),4//groups,axis=1))
        scale=8**-.5
        kwargs=dict(rotary_query=rq,rotary_key=rk,rotary_width=4,scale=scale)
    scores=np.where(valid[:,None,:],scores*scale,-np.inf)
    m=np.max(scores,axis=-1,keepdims=True)
    w=np.exp(scores-np.where(np.isfinite(m),m,0))
    w/=np.where(w.sum(-1,keepdims=True)>0,w.sum(-1,keepdims=True),1)
    expected=np.einsum("bht,bhtd->bhd",w,values)
    actual=block_attention(q,k,v,valid,bits=bits,key_width=7,value_width=5,block_size=block,**kwargs)
    assert actual.dtype==np.float32
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-6)

def test_jit_parity():
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    q=np.ones((1,2,3),np.float32)
    k=quantize(np.arange(15,dtype=np.float32).reshape(1,1,5,3),4)
    valid=np.ones((1,5),bool)
    def run(q,k,v,valid):
        return block_attention(q,k,v,valid,bits=4,key_width=3,value_width=3,block_size=2)
    args=(q,k,k,valid)
    np.testing.assert_allclose(run(*args),jax.jit(run)(*jax.tree_util.tree_map(jnp.asarray,args)),rtol=2e-5,atol=2e-6)

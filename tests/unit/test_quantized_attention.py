import pytest
jax=pytest.importorskip("jax")
import jax.numpy as jnp
from models.cache_quantization import quantize,dequantize
from models.quantized_attention import block_attention

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("groups",[1,2,4])
@pytest.mark.parametrize("rotary",[False,True])
def test_block_attention(bits,groups,rotary):
    keys=jax.random.split(jax.random.PRNGKey(42),5)
    q=jax.random.normal(keys[0],(2,4,5))
    k=quantize(jax.random.normal(keys[1],(2,groups,11,5)),bits)
    v=quantize(jax.random.normal(keys[2],(2,groups,11,7)),bits)
    valid=jnp.array([[False]*4+[True]*7,[False]*11])
    kwargs={}
    kd=jnp.repeat(dequantize(k,bits,5,jnp.float32),4//groups,axis=1)
    vd=jnp.repeat(dequantize(v,bits,7,jnp.float32),4//groups,axis=1)
    scores=jnp.einsum("bhd,bhtd->bht",q,kd)
    scale=5**-.5
    if rotary:
        rq=jax.random.normal(keys[3],(2,4,3))
        rk=quantize(jax.random.normal(keys[4],(2,groups,11,3)),bits)
        scale=6**-.5
        kwargs=dict(rotary_query=rq,rotary_key=rk,rotary_width=3,scale=scale)
        scores+=jnp.einsum("bhd,bhtd->bht",rq,jnp.repeat(dequantize(rk,bits,3,jnp.float32),4//groups,axis=1))
    w=jax.nn.softmax(jnp.where(valid[:,None],scores*scale,-1e30),axis=-1)
    expected=jnp.einsum("bht,bhtd->bhd",jnp.where(valid[:,None],w,0.),vd)
    actual=jax.jit(lambda q:block_attention(q,k,v,valid,bits=bits,key_width=5,value_width=7,block_size=4,**kwargs))(q)
    assert jnp.all(jnp.isfinite(actual))
    assert jnp.allclose(actual,expected,atol=2e-5,rtol=2e-5)

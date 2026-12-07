import pytest
jax = pytest.importorskip("jax")
pytest.importorskip("flax")
import jax.numpy as jnp
from models.lmtp_flax import SlimFlaxModel
from models.hybrid_cache import init_cache, cache_bytes
from models.cama_controller import plan, migrate, MemoryPolicy

def test_policy_and_migration():
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=2,
        intermediate_size=32,vocab_size=32,max_seq_len=8,ssm_layers=(0,),mamba_d_state=4)
    identity = dict(session_id="test",model_revision="test")
    budget = cache_bytes(model,1,3,sliding=True,bits=8)
    p = plan(model,1,budget,target_window=6,min_window=3,allowed_bits=(8,),allow_sliding=True)
    assert p.capacity == 3 and p.bytes == budget
    with pytest.raises(ValueError):
        plan(model,1,0,target_window=6)
    from dataclasses import replace
    cache = init_cache(model,1,6,**identity)
    k,v,_ = cache.layers[1]
    k = jnp.arange(k.size,dtype=k.dtype).reshape(k.shape)
    cache = replace(cache,position=6,layers=(cache.layers[0],(k,k,jnp.array(6,jnp.int32))))
    with pytest.raises(ValueError,match="Precision"):
        migrate(model,cache,p,**identity)
    with pytest.raises(ValueError,match="Eviction"):
        migrate(model,cache,p,allow_requantization=True,**identity)
    new = migrate(model,cache,p,allow_eviction=True,allow_requantization=True,**identity)
    assert new.position == 6 and new.capacity == 3
    assert new.layers[0] is cache.layers[0]
    from models.cache_quantization import dequantize
    q = new.layers[1][0]
    assert jnp.all(jnp.abs(dequantize(q,8,8,model.dtype)-k[:,:,3:6]) <= q.scales/2+1e-5)
    grow = MemoryPolicy(6,8,True,cache_bytes(model,1,6,sliding=True,bits=8))
    with pytest.raises(ValueError,match="grow"):
        migrate(model,new,grow,**identity)

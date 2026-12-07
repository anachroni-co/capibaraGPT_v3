import numpy as np
import pytest
tf=pytest.importorskip("tensorflow")
jax=pytest.importorskip("jax")
pytest.importorskip("flax")
import jax.numpy as jnp
from models.lmtp_flax import FlaxTransformerBlock
from models.litert_transformer import export_transformer_block

@pytest.mark.parametrize("kv,rank",[(4,None),(2,None),(1,None),(None,5)])
@pytest.mark.parametrize("sliding",[False,True])
def test_transformer_export(tmp_path,kv,rank,sliding):
    T=3 if sliding else 6
    model=FlaxTransformerBlock(16,4,24,8,num_kv_heads=kv,mla_rank=rank)
    x=jax.random.normal(jax.random.PRNGKey(1),(1,6,16))
    variables=model.init(jax.random.PRNGKey(2),x)
    path=export_transformer_block(tmp_path/"block.tflite",variables["params"],batch=1,
        hidden_size=16,num_heads=4,intermediate_size=24,capacity=T,max_seq_len=8,
        num_kv_heads=kv,mla_rank=rank,sliding=sliding)
    interpreter=tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    run=interpreter.get_signature_runner()
    a=np.zeros((1,1 if rank else kv,T,rank or 4),np.float32)
    b=np.zeros((1,1 if rank else kv,T,4),np.float32)
    cache=(jnp.asarray(a),jnp.asarray(b),jnp.int32(0))
    if sliding:
        cache+= (jnp.array(True),)
    for t in range(6):
        expected,cache=model.apply(variables,x[:,t:t+1],cache=cache,return_cache=True)
        result=run(x=np.asarray(x[:,t]),cache1=a,cache2=b,position=np.int32(t))
        a,b=result["next_cache1"],result["next_cache2"]
        assert int(result["next_position"])==t+1
        for actual,ref in [(result["output"],expected[:,0]),(a,cache[0]),(b,cache[1])]:
            np.testing.assert_allclose(actual,np.asarray(ref),atol=5e-5,rtol=5e-5)

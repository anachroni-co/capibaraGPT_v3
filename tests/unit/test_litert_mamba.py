import numpy as np
import pytest
tf=pytest.importorskip("tensorflow")
jax=pytest.importorskip("jax")
pytest.importorskip("flax")
import jax.numpy as jnp
from models.lmtp_flax import FlaxMambaBlock
from models.litert_mamba import export_mamba_block

def test_mamba_export(tmp_path):
    model=FlaxMambaBlock(8,d_state=3,d_conv=4,expand=2,dtype=jnp.float32)
    x=jax.random.normal(jax.random.PRNGKey(1),(2,6,8))
    valid=jnp.array([[True]*6,[True,False,True,True,True,True]])
    reset=jnp.array([[False,False,False,True,False,False],[False]*6])
    variables=model.init(jax.random.PRNGKey(2),x,mask=valid,reset=reset)
    expected,(h,c)=model.apply(variables,x,mask=valid,reset=reset,return_state=True)
    path=export_mamba_block(tmp_path/"mamba.tflite",variables["params"],batch=2,hidden_size=8,d_state=3)
    interpreter=tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    run=interpreter.get_signature_runner()
    state=np.zeros((2,16,3),np.float32)
    history=np.zeros((2,3,16),np.float32)
    outputs=[]
    for t in range(6):
        result=run(x=np.asarray(x[:,t]),state=state,history=history,
                   valid=np.asarray(valid[:,t]),reset=np.asarray(reset[:,t]))
        state,history=result["next_state"],result["next_history"]
        outputs.append(result["output"])
    for a,b in [(np.stack(outputs,axis=1),expected),(state,h),(history,c)]:
        np.testing.assert_allclose(a,np.asarray(b),atol=5e-5,rtol=5e-5)

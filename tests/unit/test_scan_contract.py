import numpy as np
import jax
import jax.numpy as jnp
import pytest
from models.selective_scan import selective_scan

@pytest.mark.parametrize("mode",["reference","sequential","associative","chunked"])
def test_scalar_oracle(mode):
    dt=np.array([.2,.3,.4,.5,.6],np.float32)
    u=np.array([1.,-2.,3.,4.,-1.],np.float32)
    valid=np.array([True,False,True,True,True])
    reset=np.array([False,True,False,True,False])
    h=2.
    expected=[]
    for d,x,m,r in zip(dt,u,valid,reset):
        if m:
            h=np.exp(-.7*d)*(0. if r else h)+d*1.3*x
        expected.append(h*.8)
    def run(x):
        return selective_scan(jnp.asarray(dt)[None,:,None],jnp.array([[-.7]]),
            jnp.full((1,5,1),1.3),jnp.full((1,5,1),.8),x[None,:,None],
            jnp.asarray(valid)[None,:],reset=jnp.asarray(reset)[None,:],
            initial_state=jnp.array([[[2.]]]),mode=mode,chunk_size=3)
    y,state=run(jnp.asarray(u))
    np.testing.assert_allclose(np.asarray(y).ravel(),expected,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(state,[[[h]]],rtol=1e-6)
    grad=jax.grad(lambda x:run(x)[1].sum())(jnp.asarray(u))
    np.testing.assert_allclose(grad,[0,0,0,.5*1.3*np.exp(-.7*.6),.6*1.3],atol=1e-6)

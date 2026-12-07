import pytest
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from models.pallas_scan import pallas_scan
from models.selective_scan import selective_scan

@pytest.mark.parametrize("interpret",[True,False])
def test_pallas_forward(interpret):
    if not interpret and jax.default_backend()!="tpu":
        pytest.skip("Native TPU required")
    x = jax.random.normal(jax.random.PRNGKey(0),(1,5,128))
    dt = jnp.full_like(x,.1)
    A = -jnp.ones((128,8))
    B = C = jnp.ones((1,5,8))
    valid = jnp.array([[True,True,False,True,True]])
    reset = jnp.array([[False,False,False,True,False]])
    h = jnp.ones((1,128,8))
    expected = selective_scan(dt,A,B,C,x,valid,initial_state=h,reset=reset)
    actual = pallas_scan(dt,A,B,C,x,valid,initial_state=h,reset=reset,interpret=interpret)
    for a,b in zip(actual,expected):
        assert jnp.allclose(a,b,atol=2e-5,rtol=2e-5)

import pytest
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from models.scan_dispatch import ScanCapabilities, plan_scan, execute_scan

@pytest.mark.parametrize("platform,expected",[("cpu","sequential"),("gpu","chunked"),("tpu","chunked")])
def test_dispatch(platform,expected):
    caps = ScanCapabilities(platform,"synthetic",False)
    p = plan_scan(caps,batch=1,length=9,dim=2,state_size=3,coefficient_budget=192)
    assert p.mode == expected
    assert p.coefficient_bytes <= 192
    dt = jnp.full((1,9,2),.1)
    A = -jnp.ones((2,3))
    B = C = jnp.ones((1,9,3))
    x = jnp.arange(18,dtype=jnp.float32).reshape(1,9,2)
    valid = jnp.ones((1,9),dtype=bool)
    reset = jnp.zeros_like(valid).at[:,5].set(True)
    ref = plan_scan(caps,batch=1,length=9,dim=2,state_size=3,coefficient_budget=432,mode="reference")
    a,b = execute_scan(ref,dt,A,B,C,x,valid,reset=reset)
    c,d = jax.jit(lambda x:execute_scan(p,dt,A,B,C,x,valid,reset=reset))(x)
    assert jnp.allclose(a,c,atol=1e-5)
    assert jnp.allclose(b,d,atol=1e-5)

def test_budget_rejection():
    caps = ScanCapabilities("cpu","synthetic",False)
    with pytest.raises(ValueError):
        plan_scan(caps,batch=1,length=9,dim=2,state_size=3,coefficient_budget=47)
    with pytest.raises(ValueError):
        plan_scan(caps,batch=1,length=9,dim=2,state_size=3,coefficient_budget=192,mode="associative")

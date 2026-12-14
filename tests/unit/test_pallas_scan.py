import pytest
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from models.pallas_scan import pallas_scan
from models.selective_scan import selective_scan

@pytest.mark.parametrize("target",["tpu","gpu"])
@pytest.mark.parametrize("interpret",[True,False])
def test_pallas_forward(interpret,target):
    if not interpret and jax.default_backend()!=target:
        pytest.skip(f"Native {target} required")
    x = jax.random.normal(jax.random.PRNGKey(0),(1,5,128))
    dt = jnp.full_like(x,.1)
    A = -jnp.ones((128,8))
    B = C = jnp.ones((1,5,8))
    valid = jnp.array([[True,True,False,True,True]])
    reset = jnp.array([[False,False,False,True,False]])
    h = jnp.ones((1,128,8))
    expected = selective_scan(dt,A,B,C,x,valid,initial_state=h,reset=reset)
    actual = pallas_scan(dt,A,B,C,x,valid,initial_state=h,reset=reset,interpret=interpret,target=target)
    for a,b in zip(actual,expected):
        assert jnp.allclose(a,b,atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize("dtype",[jnp.float32,jnp.bfloat16])
@pytest.mark.parametrize("target",["tpu","gpu"])
@pytest.mark.parametrize("interpret",[True,False])
def test_pallas_vjp(dtype,interpret,target):
    if not interpret and jax.default_backend()!=target:
        pytest.skip(f"Native {target} required")
    x = jax.random.normal(jax.random.PRNGKey(9),(1,5,128)).astype(dtype)
    dt = jnp.full_like(x,.1)
    A = -jnp.ones((128,8),dtype)
    B = jnp.full((1,5,8),.2,dtype)
    C = jnp.full((1,5,8),.3,dtype)
    h = jnp.ones((1,128,8),jnp.float32)
    valid = jnp.array([[True,True,False,True,True]])
    reset = jnp.array([[False,False,False,True,False]])
    def loss(fn,dt,A,B,C,x,h,m,r):
        y,s = fn(dt,A,B,C,x,m,initial_state=h,reset=r)
        return jnp.mean(y*y)+.3*jnp.mean(s*s)
    def candidate(*args):
        return loss(lambda *a,**kw:pallas_scan(*a,interpret=interpret,target=target,**kw),*args)
    def reference(*args):
        return loss(selective_scan,*args)
    args = (dt,A,B,C,x,h,valid,reset)
    ref = jax.jit(jax.grad(reference,argnums=tuple(range(6))))(*args)
    got = jax.jit(jax.grad(candidate,argnums=tuple(range(6))))(*args)
    tol = 2e-3 if dtype==jnp.bfloat16 else 2e-5
    for a,b in zip(got,ref):
        assert jnp.all(jnp.isfinite(a))
        assert jnp.allclose(a.astype(jnp.float32),b.astype(jnp.float32),atol=tol,rtol=tol)

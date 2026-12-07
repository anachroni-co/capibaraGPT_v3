import jax
import jax.numpy as jnp
import pytest
from models.selective_scan import selective_scan


@pytest.mark.parametrize("mode", ["sequential", "associative", "chunked"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_scan_parity(mode, dtype):
    keys = jax.random.split(jax.random.PRNGKey(42), 6)
    dt = jax.random.uniform(keys[0], (2, 11, 4), minval=.01, maxval=.3).astype(dtype)
    A = -jax.random.uniform(keys[1], (4, 3), minval=.1, maxval=2)
    B = jax.random.normal(keys[2], (2, 11, 3)).astype(dtype)
    C = jax.random.normal(keys[3], (2, 11, 3)).astype(dtype)
    x = jax.random.normal(keys[4], (2, 11, 4)).astype(dtype)
    h = jax.random.normal(keys[5], (2, 4, 3))
    valid = jnp.array([[1]*9+[0]*2, [0,1,1,0,1,1,1,1,1,1,1]], dtype=bool)
    def run(dt, A, B, C, x, mode):
        return selective_scan(dt, A, B, C, x, valid, mode=mode,
                              chunk_size=4, initial_state=h)
    ref = run(dt,A,B,C,x,"reference")
    got = jax.jit(lambda *args: run(*args,mode))(dt,A,B,C,x)
    for a,b in zip(ref,got):
        assert jnp.allclose(a,b,rtol=2e-5,atol=2e-5)
    # Differentiate FP32 inputs to avoid BF16 gradient rounding.
    args = tuple(v.astype(jnp.float32) for v in (dt,A,B,C,x))
    def loss(*args, mode):
        y, h = run(*args,mode)
        return jnp.mean(y*y)+jnp.mean(h*h)
    grad = lambda m: jax.grad(lambda *a: loss(*a,mode=m), argnums=(0,1,2,3,4))(*args)
    for a,b in zip(grad("reference"),grad(mode)):
        assert jnp.allclose(a,b,rtol=1e-4,atol=2e-5)


@pytest.mark.parametrize("mode", ["reference","sequential","associative","chunked"])
def test_streaming_and_padding(mode):
    dt = jnp.full((1,9,2), .1)
    A = -jnp.ones((2,3))
    B = C = jnp.ones((1,9,3))
    x = jnp.arange(18,dtype=jnp.float32).reshape(1,9,2)
    valid = jnp.ones((1,9),dtype=bool)
    def part(a,b,h=None):
        return selective_scan(dt[:,a:b],A,B[:,a:b],C[:,a:b],x[:,a:b],
                              valid[:,a:b],mode=mode,chunk_size=4,initial_state=h)
    y,h = part(0,9)
    y1,h1 = part(0,5)
    y2,h2 = part(5,9,h1)
    assert jnp.allclose(y,jnp.concatenate([y1,y2],axis=1),atol=1e-5)
    assert jnp.allclose(h,h2,atol=1e-5)
    _,held = selective_scan(dt,A,B,C,x,jnp.zeros_like(valid),mode=mode,initial_state=h)
    assert jnp.array_equal(held,h)

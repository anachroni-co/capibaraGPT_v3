import numpy as np
import pytest
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from models.pallas_scan import pallas_scan
from models.selective_scan import selective_scan
from models.cpu_scan import cpu_scan

# Stable IDs for the strict native gate; interpreted results never count.
PALLAS_TARGETS = [
    pytest.param(True, "tpu", id="interpret_tpu"),
    pytest.param(True, "gpu", id="interpret_gpu"),
    pytest.param(False, "tpu", id="native_tpu"),
    pytest.param(False, "gpu", id="native_gpu"),
]


@pytest.mark.parametrize("interpret,target", PALLAS_TARGETS)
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
@pytest.mark.parametrize("interpret,target", PALLAS_TARGETS)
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

    

@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("interpret,target", PALLAS_TARGETS)
@pytest.mark.parametrize("pattern", ["mixed", "all_padding"])
def test_pallas_mask_reset_regression(dtype, interpret, target, pattern):
    """Capibara-specific regression, not the upstream libtpu reproducer."""
    if not interpret and jax.default_backend() != target:
        pytest.skip(f"Native {target} required")

    # Two batches and two channel tiles: distinct state, masks and resets.
    batch, length, dim, n = 2, 8, 256, 8
    rng = np.random.default_rng(42)
    def array(shape, scale):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype=dtype)

    x = array((batch, length, dim), .2)
    dt = jnp.full_like(x, .1)
    A = -jnp.abs(array((dim, n), .5))
    B, C = array((batch, length, n), .3), array((batch, length, n), .3)
    h = array((batch, dim, n), .2).astype(jnp.float32)
    valid = jnp.array([[1, 1, 0, 1, 1, 0, 1, 1],
                       [1, 0, 1, 0, 1, 1, 0, 1]], dtype=bool)
    if pattern == "all_padding":
        valid = valid.at[1].set(False)
    reset = jnp.array([[0, 0, 1, 1, 0, 1, 0, 0],
                       [1, 1, 0, 1, 1, 0, 1, 0]], dtype=bool)

    def invoke(dt, A, B, C, x, h, valid, reset):
        return pallas_scan(dt, A, B, C, x, valid, initial_state=h,
                           reset=reset, interpret=interpret, target=target)

    # Independent NumPy forward oracle; BF16 inputs are converted after rounding.
    args = (dt, A, B, C, x, h, valid, reset)
    oracle = cpu_scan(*(np.asarray(v, dtype=np.float32) for v in args[:5]),
                      np.asarray(valid), initial_state=np.asarray(h),
                      reset=np.asarray(reset))
    run = jax.jit(invoke)
    y, state = run(*args)
    tol = 2e-3 if dtype == jnp.bfloat16 else 2e-5
    for actual, expected in zip((y, state), oracle):
        assert np.isfinite(np.asarray(actual)).all()
        np.testing.assert_allclose(np.asarray(actual), expected, atol=tol, rtol=tol)

    # Reset on a masked token must not clear state.
    effective_reset = reset & valid
    clean_y, clean_state = run(*args[:-1], effective_reset)
    np.testing.assert_allclose(clean_y, y, atol=tol, rtol=tol)
    np.testing.assert_allclose(clean_state, state, atol=tol, rtol=tol)
    if pattern == "all_padding":
        np.testing.assert_array_equal(np.asarray(state[1]), np.asarray(h[1]))

    # A reset on a valid token must isolate later outputs from the old document.
    changed = x.at[0, :3].add(jnp.asarray(.75, dtype=dtype))
    isolated_y, isolated_state = run(dt, A, B, C, changed, h, valid, reset)
    np.testing.assert_allclose(isolated_y[0, 3:], y[0, 3:], atol=tol, rtol=tol)
    np.testing.assert_allclose(isolated_state, state, atol=tol, rtol=tol)
    # No cross-batch contamination; padding output semantics remain unchanged.
    np.testing.assert_allclose(isolated_y[1], y[1], atol=tol, rtol=tol)

    def objective(x):
        out, final = invoke(dt, A, B, C, x, h, valid, reset)
        return jnp.mean(out * out) + jnp.mean(final * final)

    dx = jax.jit(jax.grad(objective))(x).astype(jnp.float32)
    assert np.isfinite(np.asarray(dx)).all()
    np.testing.assert_array_equal(np.asarray(dx)[~np.asarray(valid)], 0.)

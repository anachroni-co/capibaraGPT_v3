"""FP32 selective recurrence; preserves legacy dt*B discretization."""
import jax
import jax.numpy as jnp
from jax import lax


def selective_scan(dt, A, B, C, x, valid, *, mode="sequential",
                   chunk_size=64, initial_state=None):
    """Inputs B,L,D (dt,x), D,N (A), B,L,N (B,C), B,L (valid).
    Returns B,L,D outputs and B,D,N final state. Padding holds state.
    No packed-document reset semantics yet.
    """
    dt, A, B, C, x = (v.astype(jnp.float32) for v in (dt, A, B, C, x))
    batch, length, dim = x.shape
    if length == 0:
        raise ValueError("Empty sequence")
    h = (jnp.zeros((batch, dim, A.shape[-1]), jnp.float32)
         if initial_state is None else initial_state.astype(jnp.float32))
    inputs = tuple(jnp.swapaxes(v, 0, 1) for v in (dt, B, C, x, valid.astype(bool)))

    def coefficients(d, b, u, m):
        a = jnp.exp(d[..., None] * A)
        q = (d[..., None] * b[..., None, :]) * u[..., None]
        return jnp.where(m[..., None, None], a, 1.), jnp.where(m[..., None, None], q, 0.)

    def step(state, values):
        d, b, c, u, m = values
        a, q = coefficients(d, b, u, m)
        state = a * state + q
        return state, jnp.einsum("bdn,bn->bd", state, c)

    def combine(left, right):
        a, q = left
        b, r = right
        return b * a, b * q + r

    def parallel(state, values):
        d, b, c, u, m = values
        a, q = coefficients(d, b, u, m)
        aa, qq = lax.associative_scan(combine, (a, q))
        states = aa * state[None] + qq
        return states[-1], jnp.einsum("tbdn,tbn->tbd", states, c)

    if mode == "reference":
        d, b, c, u, m = inputs
        a, q = coefficients(d, b, u, m)
        def ref_step(state, values):
            a_t, q_t, c_t = values
            state = a_t * state + q_t
            return state, jnp.einsum("bdn,bn->bd", state, c_t)
        h, y = lax.scan(ref_step, h, (a, q, c))
    elif mode == "sequential":
        h, y = lax.scan(jax.checkpoint(step), h, inputs)
    elif mode == "associative":
        h, y = parallel(h, inputs)
    elif mode == "chunked":
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        pad = (-length) % chunk_size
        chunks = tuple(jnp.pad(v, [(0, pad)] + [(0, 0)] * (v.ndim - 1))
                       .reshape((-1, chunk_size) + v.shape[1:]) for v in inputs)
        h, y = lax.scan(jax.checkpoint(parallel), h, chunks)
        y = y.reshape((-1, batch, dim))[:length]
    else:
        raise ValueError(f"Unknown scan mode: {mode}")
    return jnp.swapaxes(y, 0, 1), h

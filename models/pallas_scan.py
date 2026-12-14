"""Shared experimental Pallas recurrence; native TPU/GPU lowering unverified."""
import jax
import jax.numpy as jnp
from jax import lax
from models.selective_scan import selective_scan

def pallas_scan(dt,A,B,C,x,valid,*,initial_state=None,reset=None,interpret=False,target='tpu'):
    from jax.experimental import pallas as pl
    batch,length,dim = x.shape
    n = A.shape[-1]
    if length <= 0 or dim % 128 or n % 8:
        raise ValueError("Pallas prototype requires D multiple of 128, N multiple of 8")
    if target not in ("tpu","gpu"):
        raise ValueError("Unsupported Pallas target")
    if not interpret and jax.default_backend() != target:
        raise ValueError(f"Native Pallas prototype requires {target}")
    compiler_params = None
    if target == "gpu" and not interpret:
        from jax.experimental.pallas import triton as plt
        compiler_params = plt.TritonCompilerParams(num_warps=4)
    if dt.shape != x.shape or A.shape != (dim,n) or B.shape != (batch,length,n) or C.shape != B.shape or valid.shape != (batch,length):
        raise ValueError("Invalid scan shapes")
    h = jnp.zeros((batch,dim,n),jnp.float32) if initial_state is None else initial_state.astype(jnp.float32)
    reset = jnp.zeros_like(valid,dtype=bool) if reset is None else reset.astype(bool)
    if h.shape != (batch,dim,n) or reset.shape != valid.shape:
        raise ValueError("Invalid state or reset shape")
    dt,A,B,C,x = (v.astype(jnp.float32) for v in (dt,A,B,C,x))
    def forward(dt,A,B,C,x,h,m,r):
        # One program per batch and channel tile; sequence loop stays local.
        def kernel(d,a,b,c,u,m,r,initial,y,final):
            state = initial[0,:,:]
            def step(t,state):
                active = m[0,t] != 0
                clear = (r[0,t] != 0) & active
                decay = jnp.exp(d[0,t,:][:,None]*a[:,:])
                q = d[0,t,:][:,None]*b[0,t,:][None,:]*u[0,t,:][:,None]
                state = jnp.where(active,jnp.where(clear,0.,decay*state)+q,state)
                y[0,t,:] = jnp.sum(state*c[0,t,:][None,:],axis=-1)
                return state
            final[0,:,:] = lax.fori_loop(0,length,step,state)
        tile = 128
        seq = pl.BlockSpec((1,length,tile),lambda i,j:(i,0,j))
        bc = pl.BlockSpec((1,length,n),lambda i,j:(i,0,0))
        mask = pl.BlockSpec((1,length),lambda i,j:(i,0))
        state = pl.BlockSpec((1,tile,n),lambda i,j:(i,j,0))
        aa = pl.BlockSpec((tile,n),lambda i,j:(j,0))
        return pl.pallas_call(kernel,
            out_shape=(jax.ShapeDtypeStruct(x.shape,jnp.float32),jax.ShapeDtypeStruct(h.shape,jnp.float32)),
            grid=(batch,dim//tile),in_specs=(seq,aa,bc,bc,seq,mask,mask,state),
            out_specs=(seq,state),interpret=interpret,compiler_params=compiler_params)(dt,A,B,C,x,m.astype(jnp.int32),r.astype(jnp.int32),h)
    # Masks are explicit arguments to avoid capturing traced values in custom VJP.
    def reference(dt,A,B,C,x,h,m,r):
        return selective_scan(dt,A,B,C,x,m,initial_state=h,reset=r,mode="sequential")
    @jax.custom_vjp
    def differentiable(dt,A,B,C,x,h,m,r):
        return forward(dt,A,B,C,x,h,m,r)

    def fwd(dt,A,B,C,x,h,m,r):
        args = (dt,A,B,C,x,h,m,r)
        return forward(*args), args

    def bwd(args,cotangents):
        dt,A,B,C,x,h,m,r = args
        def replay(dt,A,B,C,x,h):
            return reference(dt,A,B,C,x,h,m,r)
        _, pullback = jax.vjp(replay,dt,A,B,C,x,h)
        return (*pullback(cotangents),None,None)

    differentiable.defvjp(fwd,bwd)
    return differentiable(dt,A,B,C,x,h,valid.astype(bool),reset)

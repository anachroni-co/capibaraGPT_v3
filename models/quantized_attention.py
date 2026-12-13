"""Blockwise inference reference, not a certified fused hardware kernel."""
import numpy as np
from models.cache_quantization import _namespace
from models.cache_quantization import QuantizedBuffer, dequantize

def block_attention(q,k,v,valid,*,bits,key_width,value_width,block_size=64,
                    rotary_query=None,rotary_key=None,rotary_width=None,scale=None):
    """Single-query grouped attention. q [B,H,D], buffers [B,K,T,Dpacked].
    MLA uses K=1, absorbed content query and latent values, plus rotary scores.
    valid [B,T] marks occupied slots; no ordering assumption.
    """
    jnp = _namespace(q)
    if jnp is np:
        def slice_block(a,start,size,axis):
            index=[slice(None)]*a.ndim
            index[axis]=slice(start,start+size)
            return a[tuple(index)]
        def loop(start,end,fn,carry):
            for i in range(start,end):
                carry=fn(i,carry)
            return carry
    else:
        from jax import lax
        slice_block=lax.dynamic_slice_in_dim
        loop=lax.fori_loop
    if bits not in (4,8) or block_size<=0 or q.ndim!=3:
        raise ValueError("Invalid attention configuration")
    b,h,d=q.shape
    bk,g,t,_=k.codes.shape
    if min(b,h,d,g,t,value_width)<=0 or bk!=b or h%g or d!=key_width or valid.shape!=(b,t):
        raise ValueError("Invalid attention dimensions")
    def check(buf,width):
        packed=(width+1)//2 if bits==4 else width
        if buf.codes.shape!=(b,g,t,packed) or buf.scales.shape!=(b,g,t,1):
            raise ValueError("Invalid quantized buffer shape")
    check(k,key_width)
    check(v,value_width)
    rotary=rotary_query is not None
    if rotary != (rotary_key is not None):
        raise ValueError("Rotary query and key must be paired")
    if rotary:
        if rotary_width is None or rotary_query.shape!=(b,h,rotary_width):
            raise ValueError("Invalid rotary query")
        check(rotary_key,rotary_width)
        if scale is None:
            raise ValueError("MLA requires explicit original attention scale")
    scale=jnp.asarray(d**-.5 if scale is None else scale,dtype=jnp.float32)
    group=h//g
    q=q.astype(jnp.float32).reshape(b,g,group,d)
    if rotary:
        rotary_query=rotary_query.astype(jnp.float32).reshape(b,g,group,rotary_width)
    c=min(block_size,t)
    pad=(-t)%c
    def padded(buf):
        return QuantizedBuffer(*(jnp.pad(a,((0,0),(0,0),(0,pad),(0,0))) for a in buf))
    k,v=padded(k),padded(v)
    if rotary:
        rotary_key=padded(rotary_key)
    valid=jnp.pad(valid.astype(bool),((0,0),(0,pad)))
    def read(buf,i,width):
        return dequantize(QuantizedBuffer(*(slice_block(a,i*c,c,axis=2) for a in buf)),bits,width,jnp.float32)
    def step(i,carry):
        m,z,out=carry
        keys=read(k,i,key_width)
        values=read(v,i,value_width)
        scores=jnp.einsum("bgqd,bgtd->bgqt",q,keys)
        if rotary:
            scores+=jnp.einsum("bgqd,bgtd->bgqt",rotary_query,read(rotary_key,i,rotary_width))
        mask=slice_block(valid,i*c,c,axis=1)[:,None,None,:]
        scores=jnp.where(mask,scores*scale,-jnp.inf)
        new_m=jnp.maximum(m,jnp.max(scores,axis=-1))
        safe=jnp.where(jnp.isfinite(new_m),new_m,0.)
        alpha=jnp.exp(m-safe)
        w=jnp.where(mask,jnp.exp(scores-safe[...,None]),0.)
        return new_m,z*alpha+jnp.sum(w,axis=-1),out*alpha[...,None]+jnp.einsum("bgqt,bgtv->bgqv",w,values)
    shape=(b,g,group)
    _,z,out=loop(0,(t+pad)//c,step,(jnp.full(shape,-jnp.inf,dtype=jnp.float32),jnp.zeros(shape,dtype=jnp.float32),jnp.zeros(shape+(value_width,),dtype=jnp.float32)))
    return (out/jnp.where(z>0,z,1.)[...,None]).reshape(b,h,value_width)

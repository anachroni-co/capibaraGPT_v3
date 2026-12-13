"""Reference per-vector cache codecs; not TurboQuant or fused kernels."""
from typing import NamedTuple
import numpy as np

def _namespace(x):
    if isinstance(x, np.ndarray):
        return np
    import jax.numpy as jnp
    return jnp

class QuantizedBuffer(NamedTuple):
    codes: object
    scales: object

def quantize(x, bits):
    jnp = _namespace(x)
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError('Expected nonempty vector axis')
    if bits not in (4,8):
        raise ValueError("Expected 4 or 8 bits")
    x = x.astype(jnp.float32)
    limit = 127 if bits == 8 else 7
    peak = jnp.max(jnp.abs(x),axis=-1,keepdims=True)
    scale = jnp.where(peak > 0,jnp.maximum(peak/limit,jnp.finfo(jnp.float32).tiny),1.).astype(jnp.float32)
    q = jnp.clip(jnp.round(x/scale),-limit,limit).astype(jnp.int8)
    if bits == 4:
        q = (q.astype(jnp.int32)+8).astype(jnp.uint8)
        if q.shape[-1] % 2:
            q = jnp.pad(q,[(0,0)]*(q.ndim-1)+[(0,1)],constant_values=8)
        q = q[...,::2] | (q[...,1::2] << 4)
    return QuantizedBuffer(q,scale)

def dequantize(buffer,bits,width,dtype):
    q,scale = buffer
    jnp = _namespace(q)
    if bits not in (4,8) or width <= 0 or q.shape[-1] != ((width+1)//2 if bits==4 else width) or scale.shape != q.shape[:-1]+(1,):
        raise ValueError('Invalid buffer shape')
    if bits == 4:
        q = jnp.stack((q & 15,q >> 4),axis=-1).reshape(q.shape[:-1]+(q.shape[-1]*2,))
        q = q[...,:width].astype(jnp.int32)-8
    elif bits != 8:
        raise ValueError("Expected 4 or 8 bits")
    return (q.astype(jnp.float32)*scale).astype(dtype)

def logical_bytes(shape,bits):
    import math
    if bits not in (4,8):
        raise ValueError("Expected 4 or 8 bits")
    return math.prod(shape[:-1])*((shape[-1]+1)//2+4 if bits==4 else shape[-1]+4)

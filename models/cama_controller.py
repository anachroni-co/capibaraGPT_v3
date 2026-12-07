"""Host-side CAMA reference. Budgets cover logical persistent arrays only."""
from dataclasses import dataclass, replace
import jax.numpy as jnp
from models.hybrid_cache import init_cache, cache_bytes, capacity_for_budget, signature, attention_shapes
from models.cache_quantization import quantize, dequantize, QuantizedBuffer

@dataclass(frozen=True)
class MemoryPolicy:
    capacity: int
    bits: int
    sliding: bool
    bytes: int

def plan(model,batch_size,budget_bytes,*,target_window,min_window=1,
         allowed_bits=(0,8,4),allow_sliding=False):
    """Prefer caller's precision order, then largest window at that precision."""
    if not 0 < min_window <= target_window <= model.max_seq_len:
        raise ValueError("Invalid window bounds")
    if not allowed_bits or any(b not in (0,8,4) for b in allowed_bits):
        raise ValueError("Invalid precision policy")
    for bits in allowed_bits:
        if cache_bytes(model,batch_size,min_window,sliding=allow_sliding,bits=bits)>budget_bytes:
            continue
        capacity = min(target_window,capacity_for_budget(model,batch_size,budget_bytes,sliding=allow_sliding,bits=bits))
        if capacity < target_window and not allow_sliding:
            continue
        return MemoryPolicy(capacity,bits,allow_sliding,
            cache_bytes(model,batch_size,capacity,sliding=allow_sliding,bits=bits))
    raise ValueError("No permitted memory policy fits budget")

def migrate(model,cache,policy,*,session_id,model_revision,
            allow_eviction=False,allow_requantization=False):
    """Return a new cache at a token boundary; never mutate source arrays.
    Cannot restore evicted history. Precision conversion may be lossy.
    """
    if (cache.signature != signature(model) or cache.session_id != session_id
            or cache.model_revision != model_revision):
        raise ValueError("Cache identity mismatch")
    if policy.bytes != cache_bytes(model,cache.batch_size,policy.capacity,
                                    sliding=policy.sliding,bits=policy.bits):
        raise ValueError("Invalid policy accounting")
    if policy.bits != cache.bits and not allow_requantization:
        raise ValueError("Precision change requires consent")
    if not policy.sliding and cache.position > policy.capacity:
        raise ValueError("Fixed cache cannot hold current position")
    if not policy.sliding and cache.sliding and cache.position > cache.capacity:
        raise ValueError("Cannot restore evicted history")
    start = max(0,cache.position-cache.capacity) if cache.sliding else 0
    keep = max(start,cache.position-policy.capacity)
    if keep > start and not allow_eviction:
        raise ValueError("Eviction requires consent")
    # Growing a wrapped ring would expose missing historical slots under the
    # current attention mask, which tracks position but not per-slot validity.
    if cache.sliding and start > 0 and policy.capacity > cache.capacity:
        raise ValueError("Cannot grow a wrapped ring without validity metadata")
    new = init_cache(model,cache.batch_size,policy.capacity,session_id=session_id,
                     model_revision=model_revision,sliding=policy.sliding,bits=policy.bits)
    positions = jnp.arange(keep,cache.position,dtype=jnp.int32)
    src = positions % cache.capacity if cache.sliding else positions
    dst = positions % policy.capacity if policy.sliding else positions
    widths = attention_shapes(model,cache.batch_size,1)
    layers = []
    for old,fresh in zip(cache.layers,new.layers):
        if len(old)==2:
            layers.append(old)
            continue
        buffers = []
        for i,(a,b) in enumerate(zip(old[:2],fresh[:2])):
            if cache.bits == policy.bits and cache.bits:
                buffers.append(QuantizedBuffer(b.codes.at[:,:,dst,:].set(a.codes[:,:,src,:]),
                                               b.scales.at[:,:,dst,:].set(a.scales[:,:,src,:])))
            else:
                x = dequantize(a,cache.bits,widths[i][-1],model.dtype) if cache.bits else a
                x = x[:,:,src,:]
                if policy.bits:
                    q = quantize(x,policy.bits)
                    buffers.append(QuantizedBuffer(b.codes.at[:,:,dst,:].set(q.codes),
                                                   b.scales.at[:,:,dst,:].set(q.scales)))
                else:
                    buffers.append(b.at[:,:,dst,:].set(x))
        layers.append((*buffers,jnp.array(cache.position,jnp.int32),*fresh[3:]))
    return replace(new,layers=tuple(layers),position=cache.position)

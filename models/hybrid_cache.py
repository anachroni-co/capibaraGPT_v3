"""Host-checked fixed capacity cache. Keep this boundary outside JIT."""
from dataclasses import dataclass, replace
import jax
import jax.numpy as jnp
from models.cache_quantization import quantize, dequantize, logical_bytes, QuantizedBuffer


@dataclass(frozen=True)
class HybridCache:
    layers: tuple
    position: int
    capacity: int
    batch_size: int
    session_id: str
    model_revision: str
    signature: tuple
    sliding: bool = False
    bits: int = 0


def kv_heads(model):
    k = model.num_heads if model.num_kv_heads is None else model.num_kv_heads
    if k <= 0 or model.num_heads % k or model.hidden_size % model.num_heads:
        raise ValueError('Invalid grouped attention dimensions')
    return k


def attention_shapes(model,batch,capacity):
    d = model.hidden_size//model.num_heads
    if model.mla_rank is not None:
        if model.mla_rank <= 0 or model.num_kv_heads is not None:
            raise ValueError("MLA requires positive rank and no explicit KV grouping")
        return (batch,1,capacity,model.mla_rank),(batch,1,capacity,d)
    shape = (batch,kv_heads(model),capacity,d)
    return shape,shape


def signature(model):
    return (model.num_layers, model.hidden_size, model.num_heads,
            kv_heads(model), model.mla_rank, model.max_seq_len, model.ssm_layers, model.mamba_every_n,
            model.mamba_expand, model.mamba_d_state, model.mamba_d_conv,
            str(model.dtype))


def init_cache(model, batch_size, capacity, *, session_id, model_revision, sliding=False, bits=0):
    if bits not in (0,4,8):
        raise ValueError('Invalid cache precision')
    if not session_id or not model_revision:
        raise ValueError("Session and model revision required")
    if batch_size <= 0 or not 0 < capacity <= model.max_seq_len:
        raise ValueError("Invalid cache capacity or batch")
    layers = []
    for i in range(model.num_layers):
        ssm = (i in model.ssm_layers if model.ssm_layers is not None else
               model.mamba_every_n > 0 and i % model.mamba_every_n == 1 % model.mamba_every_n)
        if ssm:
            d = model.hidden_size * model.mamba_expand
            layers.append((jnp.zeros((batch_size,d,model.mamba_d_state),jnp.float32),
                           jnp.zeros((batch_size,model.mamba_d_conv-1,d),model.dtype)))
        else:
            a,b = attention_shapes(model,batch_size,capacity)
            layers.append((jnp.zeros(a,model.dtype),jnp.zeros(b,model.dtype),
                           jnp.array(0,jnp.int32)))
    if sliding:
        layers = [layer + (jnp.array(True),) if len(layer) == 3 else layer for layer in layers]
    cache = HybridCache(tuple(layers),0,capacity,batch_size,session_id,model_revision,signature(model),sliding,bits)
    if bits:
        cache = replace(cache,layers=tuple((quantize(l[0],bits),quantize(l[1],bits),*l[2:]) if len(l)>2 else l for l in cache.layers))
    return cache


def make_decode(model):
    """Reuse returned callable across steps. Host metadata never enters JIT."""
    @jax.jit
    def run(variables, ids, layers):
        return model.apply(variables,ids,cache=layers,return_cache=True)

    from functools import partial
    @partial(jax.jit,static_argnums=(3,4))
    def quantized_run(variables,ids,layers,bits,sliding):
        widths = attention_shapes(model,ids.shape[0],1)
        dense = tuple((dequantize(l[0],bits,widths[0][-1],model.dtype),
                       dequantize(l[1],bits,widths[1][-1],model.dtype),*l[2:])
                      if len(l)>2 else l for l in layers)
        logits,updated = model.apply(variables,ids,cache=dense,return_cache=True)
        result = []
        for old,new in zip(layers,updated):
            if len(old)==2:
                result.append(new)
                continue
            slot = old[2] % old[0].codes.shape[2] if sliding else old[2]
            buffers = []
            for buf,arr in zip(old[:2],new[:2]):
                fresh = quantize(jax.lax.dynamic_slice_in_dim(arr,slot,1,axis=2),bits)
                buffers.append(QuantizedBuffer(
                    jax.lax.dynamic_update_slice_in_dim(buf.codes,fresh.codes,slot,axis=2),
                    jax.lax.dynamic_update_slice_in_dim(buf.scales,fresh.scales,slot,axis=2)))
            result.append((*buffers,*new[2:]))
        return logits,tuple(result)

    def decode(variables, ids, cache, *, session_id, model_revision):
        if (cache.session_id != session_id or cache.model_revision != model_revision
                or cache.signature != signature(model)):
            raise ValueError("Cache identity mismatch")
        if ids.ndim != 2 or ids.shape[0] != cache.batch_size or ids.shape[1] == 0:
            raise ValueError("Invalid input shape")
        if cache.sliding and ids.shape[1] != 1:
            raise ValueError('Sliding cache requires single-token steps')
        limit = model.max_seq_len if cache.sliding else cache.capacity
        if cache.position < 0 or cache.position + ids.shape[1] > limit:
            raise ValueError("Cache capacity exceeded")
        if cache.bits not in (0,4,8):
            raise ValueError('Invalid cache precision')
        if len(cache.layers) != model.num_layers:
            raise ValueError("Invalid layer count")
        for i, layer in enumerate(cache.layers):
            ssm = (i in model.ssm_layers if model.ssm_layers is not None else
                   model.mamba_every_n > 0 and i % model.mamba_every_n == 1 % model.mamba_every_n)
            d = model.hidden_size * model.mamba_expand
            if ssm:
                shapes = ((cache.batch_size,d,model.mamba_d_state),
                          (cache.batch_size,model.mamba_d_conv-1,d))
                if len(layer) != 2 or tuple(v.shape for v in layer) != shapes:
                    raise ValueError("Invalid SSM state shape")
                if layer[0].dtype != jnp.float32 or layer[1].dtype != jnp.dtype(model.dtype):
                    raise ValueError("Invalid SSM dtype")
            else:
                a,b = attention_shapes(model,cache.batch_size,cache.capacity)
                if len(layer) != (4 if cache.sliding else 3) or layer[2].shape != ():
                    raise ValueError('Invalid KV state shape')
                if cache.bits:
                    for buf,shape in zip(layer[:2],(a,b)):
                        width = (shape[-1]+1)//2 if cache.bits==4 else shape[-1]
                        if not isinstance(buf,QuantizedBuffer) or buf.codes.shape != shape[:-1]+(width,) or buf.scales.shape != shape[:-1]+(1,) or buf.scales.dtype != jnp.float32 or buf.codes.dtype != (jnp.uint8 if cache.bits==4 else jnp.int8):
                            raise ValueError('Invalid quantized buffer')
                elif layer[0].shape != a or layer[1].shape != b:
                    raise ValueError("Invalid KV state shape")
                if not cache.bits and (layer[0].dtype != jnp.dtype(model.dtype) or layer[1].dtype != jnp.dtype(model.dtype)):
                    raise ValueError("Invalid KV dtype")
                if int(layer[2]) != cache.position:
                    raise ValueError("KV position mismatch")
        if cache.bits:
            if ids.shape[1] != 1:
                raise ValueError("Quantized reference requires single-token steps")
            logits,layers = quantized_run(variables,ids,cache.layers,cache.bits,cache.sliding)
        else:
            logits, layers = run(variables,ids,cache.layers)
        return logits, replace(cache,layers=layers,position=cache.position+ids.shape[1])
    return decode


def cache_bytes(model, batch_size, capacity, *, sliding=False, bits=0):
    """Logical array bytes only; excludes weights, activations and allocator."""
    if batch_size <= 0 or not 0 < capacity <= model.max_seq_len:
        raise ValueError("Invalid cache dimensions")
    size = jnp.dtype(model.dtype).itemsize
    total = 0
    for i in range(model.num_layers):
        ssm = (i in model.ssm_layers if model.ssm_layers is not None else
               model.mamba_every_n > 0 and i % model.mamba_every_n == 1 % model.mamba_every_n)
        if ssm:
            d = model.hidden_size * model.mamba_expand
            total += batch_size*d*(4*model.mamba_d_state+size*(model.mamba_d_conv-1))
        else:
            a,b = attention_shapes(model,batch_size,capacity)
            import math
            total += (logical_bytes(a,bits)+logical_bytes(b,bits) if bits else (math.prod(a)+math.prod(b))*size)+4+int(sliding)
    return total


def capacity_for_budget(model, batch_size, budget_bytes, *, sliding=True, bits=0):
    """Largest capacity within a logical cache-only budget."""
    minimum = cache_bytes(model,batch_size,1,sliding=sliding,bits=bits)
    if budget_bytes < minimum:
        raise ValueError("Budget cannot fit minimum cache")
    maximum = cache_bytes(model,batch_size,model.max_seq_len,sliding=sliding,bits=bits)
    if maximum <= budget_bytes:
        return model.max_seq_len
    per_token = cache_bytes(model,batch_size,2,sliding=sliding,bits=bits)-minimum
    return min(model.max_seq_len,1+(budget_bytes-minimum)//per_token)

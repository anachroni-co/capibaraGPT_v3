"""Host-checked fixed capacity cache. Keep this boundary outside JIT."""
from dataclasses import dataclass, replace
import jax
import jax.numpy as jnp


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


def init_cache(model, batch_size, capacity, *, session_id, model_revision, sliding=False):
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
    return HybridCache(tuple(layers),0,capacity,batch_size,session_id,model_revision,signature(model),sliding)


def make_decode(model):
    """Reuse returned callable across steps. Host metadata never enters JIT."""
    @jax.jit
    def run(variables, ids, layers):
        return model.apply(variables,ids,cache=layers,return_cache=True)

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
                if len(layer) != (4 if cache.sliding else 3) or layer[0].shape != a or layer[1].shape != b or layer[2].shape != ():
                    raise ValueError("Invalid KV state shape")
                if layer[0].dtype != jnp.dtype(model.dtype) or layer[1].dtype != jnp.dtype(model.dtype):
                    raise ValueError("Invalid KV dtype")
                if int(layer[2]) != cache.position:
                    raise ValueError("KV position mismatch")
        logits, layers = run(variables,ids,cache.layers)
        return logits, replace(cache,layers=layers,position=cache.position+ids.shape[1])
    return decode


def cache_bytes(model, batch_size, capacity, *, sliding=False):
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
            total += (math.prod(a)+math.prod(b))*size+4+int(sliding)
    return total


def capacity_for_budget(model, batch_size, budget_bytes, *, sliding=True):
    """Largest capacity within a logical cache-only budget."""
    minimum = cache_bytes(model,batch_size,1,sliding=sliding)
    if budget_bytes < minimum:
        raise ValueError("Budget cannot fit minimum cache")
    maximum = cache_bytes(model,batch_size,model.max_seq_len,sliding=sliding)
    if maximum <= budget_bytes:
        return model.max_seq_len
    per_token = cache_bytes(model,batch_size,2,sliding=sliding)-minimum
    return min(model.max_seq_len,1+(budget_bytes-minimum)//per_token)

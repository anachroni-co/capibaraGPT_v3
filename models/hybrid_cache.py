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


def signature(model):
    return (model.num_layers, model.hidden_size, model.num_heads,
            model.max_seq_len, model.ssm_layers, model.mamba_every_n,
            model.mamba_expand, model.mamba_d_state, model.mamba_d_conv,
            str(model.dtype))


def init_cache(model, batch_size, capacity, *, session_id, model_revision):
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
            shape = (batch_size,model.num_heads,capacity,model.hidden_size//model.num_heads)
            layers.append((jnp.zeros(shape,model.dtype),jnp.zeros(shape,model.dtype),
                           jnp.array(0,jnp.int32)))
    return HybridCache(tuple(layers),0,capacity,batch_size,session_id,model_revision,signature(model))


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
        if cache.position < 0 or cache.position + ids.shape[1] > cache.capacity:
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
                shape = (cache.batch_size,model.num_heads,cache.capacity,model.hidden_size//model.num_heads)
                if len(layer) != 3 or layer[0].shape != shape or layer[1].shape != shape or layer[2].shape != ():
                    raise ValueError("Invalid KV state shape")
                if layer[0].dtype != jnp.dtype(model.dtype) or layer[1].dtype != jnp.dtype(model.dtype):
                    raise ValueError("Invalid KV dtype")
                if int(layer[2]) != cache.position:
                    raise ValueError("KV position mismatch")
        logits, layers = run(variables,ids,cache.layers)
        return logits, replace(cache,layers=layers,position=cache.position+ids.shape[1])
    return decode

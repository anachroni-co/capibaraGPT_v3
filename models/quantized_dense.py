"""Reference inference Dense operator; no native integer kernel."""
import numpy as np
from models.weight_quantization import PackedWeight, storage_bytes
from models.quantized_matmul import quantized_matmul

def dense(x, kernel, bias=None, *, row_block=128):
    """Apply a Flax-layout (input, output) kernel without full unpacking."""
    x = np.asarray(x, dtype=np.float32)
    if isinstance(kernel, PackedWeight):
        return quantized_matmul(x, kernel, bias=bias, row_block=row_block)
    w = np.asarray(kernel, dtype=np.float32)
    if w.ndim != 2 or min(w.shape) <= 0 or x.ndim < 1 or x.shape[-1] != w.shape[0]:
        raise ValueError("Invalid dense dimensions")
    y = x @ w
    if bias is not None:
        b = np.asarray(bias, dtype=np.float32)
        if b.shape != (w.shape[1],):
            raise ValueError("Invalid bias")
        y += b
    return y

def dense_from_params(x, params, *, row_block=128):
    """Consume an existing checkpoint Dense subtree without copying weights."""
    return dense(x, params["kernel"], params.get("bias"), row_block=row_block)

def dense_storage_bytes(params):
    """Logical resident parameter bytes, excluding activations and workspace."""
    w = params["kernel"]
    n = storage_bytes(w) if isinstance(w, PackedWeight) else np.asarray(w).nbytes
    if params.get("bias") is not None:
        n += np.asarray(params["bias"]).nbytes
    return n

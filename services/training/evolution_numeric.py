"""Bounded numerical inspection of fully addressable restored arrays.

No implicit distributed gather, scheduler submission, or promotion.
"""
import math
from services.training.evolution import digest, hex_id


def inspect_tensors(tensors, expected, *, artifact, max_elements):
    """Mappings of stable tensor names to arrays and trusted shape/dtype specs.

    Array interface: shape, dtype, size, flat iterator; use the adapter below
    for JAX. All elements are visited, not sampled.
    """
    hex_id(artifact)
    if type(max_elements) is not int or max_elements <= 0:
        raise ValueError("Invalid element budget")
    if not expected or set(tensors) != set(expected):
        raise ValueError("Tensor inventory mismatch")
    total = 0
    for name in sorted(expected):
        a, spec = tensors[name], expected[name]
        if list(a.shape) != spec["shape"] or str(a.dtype) != spec["dtype"]:
            raise ValueError("Tensor schema mismatch")
        if str(a.dtype) not in {"float16", "float32", "float64", "bfloat16", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool"}:
            raise ValueError("Unsupported tensor dtype")
        if a.size != math.prod(a.shape) or a.size <= 0:
            raise ValueError("Invalid tensor size")
        total += a.size
        if total > max_elements:
            raise ValueError("Element budget exceeded")
    profiles = {}
    for name in sorted(expected):
        a = tensors[name]
        count = nan = inf = zeros = 0
        lo = hi = None
        for raw in a.flat:
            if count >= a.size:
                raise ValueError("Tensor element count mismatch")
            count += 1
            x = float(raw)
            if math.isnan(x):
                nan += 1
            elif math.isinf(x):
                inf += 1
            else:
                zeros += x == 0
                lo = x if lo is None else min(lo, x)
                hi = x if hi is None else max(hi, x)
        if count != a.size:
            raise ValueError("Tensor element count mismatch")
        profiles[name] = {"elements": count, "nan": nan, "inf": inf,
                          "zeros": zeros, "min": lo, "max": hi}
    return {"version": 1, "artifact": artifact, "schema": digest(expected),
            "elements": total, "profiles": profiles,
            "finite_verified": all(p["nan"] == 0 and p["inf"] == 0 for p in profiles.values())}


def inspect_restored_state(state, expected, *, artifact, max_elements):
    """JAX adapter; only fully addressable leaves, bounded before host copy."""
    import jax
    import numpy as np
    leaves, _ = jax.tree_util.tree_flatten_with_path(
        {"params": state.params, "opt_state": state.opt_state, "step": state.step})
    arrays = {}
    total = 0
    if type(max_elements) is not int or max_elements <= 0:
        raise ValueError("Invalid element budget")
    for path, leaf in leaves:
        name = jax.tree_util.keystr(path)
        if name in arrays or name not in expected:
            raise ValueError("Tensor inventory mismatch")
        if not getattr(leaf, "is_fully_addressable", True):
            raise ValueError("Distributed tensor requires collective evaluator")
        size = math.prod(getattr(leaf, "shape", ()))
        total += size
        if total > max_elements:
            raise ValueError("Element budget exceeded")
        arrays[name] = np.asarray(jax.device_get(leaf))
    return inspect_tensors(arrays, expected, artifact=artifact, max_elements=max_elements)

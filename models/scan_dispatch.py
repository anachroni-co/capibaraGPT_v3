"""Operation-level JAX dispatch; does not replace the runtime backend registry."""
from dataclasses import dataclass
from importlib.util import find_spec
from models.selective_scan import selective_scan

@dataclass(frozen=True)
class ScanCapabilities:
    platform: str
    device_kind: str
    pallas_importable: bool

def detect_capabilities(device=None):
    import jax
    if device is None:
        device = jax.devices()[0]
    return ScanCapabilities(device.platform,device.device_kind,
                            find_spec("jax.experimental.pallas") is not None)

@dataclass(frozen=True)
class ScanPlan:
    mode: str
    chunk_size: int
    coefficient_bytes: int

def plan_scan(capabilities, *, batch, length, dim, state_size,
              coefficient_budget, mode="auto", chunk_size=64):
    """Budget estimates two FP32 coefficient arrays, NOT peak memory."""
    if min(batch,length,dim,state_size,coefficient_budget,chunk_size)<=0:
        raise ValueError("Invalid scan dimensions or budget")
    unit = 8*batch*dim*state_size
    if unit > coefficient_budget:
        raise ValueError("Coefficient budget insufficient")
    if mode == "auto":
        mode = "chunked" if capabilities.platform in ("gpu","tpu") and length>1 else "sequential"
    if mode not in ("reference","sequential","associative","chunked"):
        raise ValueError("Unregistered scan mode")
    if mode == "chunked":
        chunk_size = min(chunk_size,length,coefficient_budget//unit)
    steps = length if mode in ("reference","associative") else chunk_size if mode=="chunked" else 1
    if steps*unit > coefficient_budget:
        raise ValueError("Requested scan exceeds coefficient budget")
    return ScanPlan(mode,chunk_size,steps*unit)

def execute_scan(plan,dt,A,B,C,x,valid,*,initial_state=None,reset=None):
    """All registered modes use the same recurrence and FP32 state."""
    return selective_scan(dt,A,B,C,x,valid,mode=plan.mode,
                          chunk_size=plan.chunk_size,initial_state=initial_state,reset=reset)

"""Operation-level JAX dispatch; does not replace the runtime backend registry."""
from dataclasses import dataclass
from math import isfinite
from importlib.util import find_spec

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
    from models.selective_scan import selective_scan
    return selective_scan(dt,A,B,C,x,valid,mode=plan.mode,
                          chunk_size=plan.chunk_size,initial_state=initial_state,reset=reset)


# Experimental policy only: existing plan_scan() defaults remain unchanged.
@dataclass(frozen=True)
class ScanProfileKey:
    """Exact workload and environment identity; no extrapolation across keys."""

    platform: str
    device_kind: str
    runtime_id: str
    batch: int
    length: int
    dim: int
    state_size: int
    dtype: str
    workload: str = "forward_backward"


@dataclass(frozen=True)
class ScanMeasurement:
    key: ScanProfileKey
    plan: ScanPlan
    median_seconds: float
    repetitions: int
    validated: bool


def select_profiled_scan(capabilities, key, *, coefficient_budget, measurements=()):
    """Opt-in selection of measured XLA plans; otherwise sequential XLA.

    Profiles are trusted, caller-supplied records from the benchmark protocol.
    The runtime ID must identify code, compiler, driver and device configuration.
    The current prototype supports single-device forward+backward only.
    No Pallas activation or automatic loading of external profile files.
    The coefficient budget is not a bound on total accelerator memory.
    """
    if (key.platform, key.device_kind) != (capabilities.platform, capabilities.device_kind):
        raise ValueError("Profile key does not identify this device kind")
    if not key.runtime_id or key.workload != "forward_backward":
        raise ValueError("Missing runtime identity or unsupported workload")
    shape = dict(batch=key.batch, length=key.length, dim=key.dim,
                 state_size=key.state_size, coefficient_budget=coefficient_budget)
    baseline = plan_scan(capabilities, **shape, mode="sequential")
    eligible = {}
    for result in measurements:
        if (result.key != key or result.validated is not True
                or result.repetitions < 3 or not isfinite(result.median_seconds)
                or result.median_seconds <= 0):
            continue
        if result.plan.mode not in ("sequential", "chunked"):
            continue
        try:
            checked = plan_scan(capabilities, **shape, mode=result.plan.mode,
                                chunk_size=result.plan.chunk_size)
        except ValueError:
            continue
        if checked != result.plan:
            continue
        # Duplicate measurements are ambiguous; fail closed for this plan.
        if checked in eligible:
            eligible[checked] = None
        else:
            eligible[checked] = result.median_seconds
    reference_time = eligible.get(baseline)
    if reference_time is None:
        return baseline
    # Require at least 5% lower measured latency; deterministic ordering on ties.
    faster = [(seconds, plan.chunk_size, plan) for plan, seconds in eligible.items()
              if plan.mode == "chunked" and seconds is not None
              and seconds <= reference_time * 0.95]
    return min(faster, key=lambda row: row[:2])[2] if faster else baseline

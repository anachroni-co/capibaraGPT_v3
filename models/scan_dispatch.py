"""Operation-level JAX dispatch; does not replace the runtime backend registry."""
from importlib.util import find_spec

from scan_profiles.policy import (
    ScanCapabilities as ScanCapabilities,
    ScanPlan as ScanPlan,
    ScanProfileKey as ScanProfileKey,
    ScanMeasurement as ScanMeasurement,
    plan_scan as plan_scan,
    select_profiled_scan as select_profiled_scan,
)

def detect_capabilities(device=None):
    import jax
    if device is None:
        device = jax.devices()[0]
    return ScanCapabilities(device.platform,device.device_kind,
                            find_spec("jax.experimental.pallas") is not None)

def execute_scan(plan,dt,A,B,C,x,valid,*,initial_state=None,reset=None):
    """All registered modes use the same recurrence and FP32 state."""
    from models.selective_scan import selective_scan
    return selective_scan(dt,A,B,C,x,valid,mode=plan.mode,
                          chunk_size=plan.chunk_size,initial_state=initial_state,reset=reset)

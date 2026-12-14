"""Backend-independent logical memory policy selection."""
from dataclasses import dataclass

@dataclass(frozen=True)
class MemoryPolicy:
    capacity: int
    bits: int
    sliding: bool
    bytes: int

def select_policy(cost,budget_bytes,*,target_window,min_window=1,allowed_bits=(0,8,4),allow_sliding=False,prefer_context=False):
    if not 0<min_window<=target_window or budget_bytes<0:
        raise ValueError("Invalid budget or window")
    if not allowed_bits or any(b not in (0,8,4) for b in allowed_bits):
        raise ValueError("Invalid precision policy")
    candidates=[]
    for bits in allowed_bits:
        if cost(min_window,bits)>budget_bytes: continue
        lo,hi=min_window,target_window
        while lo<hi:
            mid=(lo+hi+1)//2
            if cost(mid,bits)<=budget_bytes: lo=mid
            else: hi=mid-1
        if lo<target_window and not allow_sliding: continue
        candidate=MemoryPolicy(lo,bits,allow_sliding,cost(lo,bits))
        if not prefer_context: return candidate
        candidates.append(candidate)
    if candidates: return max(candidates,key=lambda p:p.capacity)
    raise ValueError("No permitted memory policy fits budget")

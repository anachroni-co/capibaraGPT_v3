"""Portable CPU inference reference, not a native NEON/SVE kernel."""
from dataclasses import dataclass
import platform
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class CPUCapabilities:
    architecture: str
    neon: bool
    sve: bool
    sve2: bool

def detect_cpu():
    arch = platform.machine().lower()
    features = set()
    if arch in ("aarch64","arm64"):
        try:
            rows = [set(line.split(":",1)[1].lower().split())
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.lower().startswith("features") and ":" in line]
            if rows:
                features = set.intersection(*rows)
        except OSError:
            pass
    return CPUCapabilities(arch,"asimd" in features,"sve" in features,"sve2" in features)

def recurrent_step(dt,A,B,C,x,state,valid,reset):
    """Single token: dt,x [B,D], A [D,N], B,C [B,N], state [B,D,N]."""
    dt,A,B,C,x,state = (np.asarray(v,dtype=np.float32) for v in (dt,A,B,C,x,state))
    valid,reset = np.asarray(valid,dtype=bool),np.asarray(reset,dtype=bool)
    if x.ndim != 2 or A.ndim != 2:
        raise ValueError("Invalid input rank")
    batch,dim = x.shape
    n = A.shape[1]
    if min(batch,dim,n)<=0 or dt.shape != x.shape or A.shape != (dim,n) or B.shape != (batch,n) or C.shape != B.shape or state.shape != (batch,dim,n) or valid.shape != (batch,) or reset.shape != valid.shape:
        raise ValueError("Invalid recurrent step shapes")
    decay = np.exp(dt[...,None]*A)
    q = dt[...,None]*B[:,None,:]*x[...,None]
    decay = np.where((valid & reset)[:,None,None],np.float32(0),decay)
    decay = np.where(valid[:,None,None],decay,np.float32(1))
    q = np.where(valid[:,None,None],q,np.float32(0))
    h = decay*state+q
    y = np.sum(h*C[:,None,:],axis=-1,dtype=np.float32)
    return y,h

def cpu_scan(dt,A,B,C,x,valid,*,initial_state=None,reset=None):
    """Sequence wrapper; no full sequence coefficient allocation."""
    x = np.asarray(x,dtype=np.float32)
    dt,A,B,C = (np.asarray(v,dtype=np.float32) for v in (dt,A,B,C))
    valid = np.asarray(valid,dtype=bool)
    if x.ndim != 3 or A.ndim != 2:
        raise ValueError("Invalid scan rank")
    batch,length,dim = x.shape
    n = A.shape[1]
    reset = np.zeros_like(valid) if reset is None else np.asarray(reset,dtype=bool)
    h = np.zeros((batch,dim,n),np.float32) if initial_state is None else np.asarray(initial_state,dtype=np.float32)
    if min(batch,length,dim,n)<=0 or dt.shape != x.shape or A.shape != (dim,n) or B.shape != (batch,length,n) or C.shape != B.shape or valid.shape != (batch,length) or reset.shape != valid.shape or h.shape != (batch,dim,n):
        raise ValueError("Invalid scan shapes")
    y = np.empty_like(x)
    for t in range(length):
        y[:,t],h = recurrent_step(dt[:,t],A,B[:,t],C[:,t],x[:,t],h,valid[:,t],reset[:,t])
    return y,h

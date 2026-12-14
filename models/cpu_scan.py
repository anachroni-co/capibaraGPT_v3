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
    dotprod: bool = False
    i8mm: bool = False
    bf16: bool = False
    sve_vector_bytes: int | None = None
    source: str = 'unknown'

def _linux_arm_features():
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    getauxval=libc.getauxval
    getauxval.argtypes=[ctypes.c_ulong]
    getauxval.restype=ctypes.c_ulong
    ctypes.set_errno(0)
    hw=getauxval(16)
    if ctypes.get_errno(): raise OSError("AT_HWCAP unavailable")
    ctypes.set_errno(0)
    hw2=getauxval(26)
    if ctypes.get_errno(): hw2=0
    features={name for name,bit in (("asimd",1),("asimddp",20),("sve",22)) if hw & (1<<bit)}
    features.update(name for name,bit in (("sve2",1),("i8mm",13),("bf16",14)) if hw2 & (1<<bit))
    return features

def _sve_length():
    import ctypes
    try:
        prctl=ctypes.CDLL(None,use_errno=True).prctl
        prctl.argtypes=[ctypes.c_int]+[ctypes.c_ulong]*4
        prctl.restype=ctypes.c_int
        result=prctl(51,0,0,0,0)
        return result & 0xffff if result>=0 else None
    except (OSError,AttributeError):
        return None

def detect_cpu():
    arch=platform.machine().lower()
    features=set()
    source="unknown"
    if arch in ("aarch64","arm64") and platform.system()=="Linux":
        try:
            features=_linux_arm_features()
            source="auxv"
        except (OSError,AttributeError):
            try:
                rows=[set(line.split(":",1)[1].lower().split())
                      for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.lower().startswith("features") and ":" in line]
                if rows:
                    features=set.intersection(*rows)
                    source="cpuinfo"
            except OSError:
                pass
    sve="sve" in features
    return CPUCapabilities(arch,"asimd" in features,sve,sve and "sve2" in features,
                           "asimddp" in features,"i8mm" in features,"bf16" in features,
                           _sve_length() if sve else None,source)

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

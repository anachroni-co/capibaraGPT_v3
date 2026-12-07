"""Offline symmetric weight PTQ. Not a LiteRT packed-weight kernel."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PackedWeight:
    codes: np.ndarray
    scales: np.ndarray
    shape: tuple
    bits: int
    group_size: int

def quantize_weight(weight, *, bits=4, group_size=64):
    x=np.asarray(weight,dtype=np.float32)
    if x.ndim!=2 or min(x.shape)<=0 or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty matrix")
    if bits not in (4,8) or group_size<=0 or group_size%2:
        raise ValueError("Expected INT4/INT8 and positive even group size")
    rows,cols=x.shape
    groups=(cols+group_size-1)//group_size
    a=np.pad(x,((0,0),(0,groups*group_size-cols))).reshape(rows,groups,group_size)
    limit=7 if bits==4 else 127
    peak=np.max(np.abs(a),axis=-1,keepdims=True)
    scales=np.where(peak>0,np.maximum(peak/limit,np.finfo(np.float32).tiny),1.).astype(np.float32)
    q=np.clip(np.rint(a/scales),-limit,limit).astype(np.int8)
    if bits==4:
        u=(q.astype(np.int16)+8).astype(np.uint8)
        q=u[...,::2] | (u[...,1::2]<<4)
    return PackedWeight(q,scales,x.shape,bits,group_size)

def dequantize_weight(p):
    if p.bits==4:
        u=np.stack((p.codes&15,p.codes>>4),axis=-1).reshape(*p.codes.shape[:-1],p.group_size)
        q=u.astype(np.int16)-8
    elif p.bits==8:
        q=p.codes
    else:
        raise ValueError("Unsupported bits")
    return (q.astype(np.float32)*p.scales).reshape(p.shape[0],-1)[:,:p.shape[1]]

def storage_bytes(p):
    return p.codes.nbytes+p.scales.nbytes

def candidate_bits(path, *, default=4):
    """Allowlist for known canonical matrix parameters; unknowns stay FP32."""
    if default not in (4,8):
        raise ValueError("Unsupported bits")
    parts=path.split("/")
    if path=="embed/embedding" or path=="lm_head/kernel":
        return 8
    if len(parts)<3:
        return 32
    if parts[0].startswith("mamba_"):
        return default if parts[1] in ("Dense_0","Dense_3") and parts[2:]==["kernel"] else 32
    if parts[0].startswith("transformer_"):
        if parts[1] in ("FlaxSlimAttention_0","FlaxSlimMLP_0") and len(parts)==4 and parts[2] in ("Dense_0","Dense_1","Dense_2","Dense_3") and parts[3]=="kernel":
            return default
    return 32

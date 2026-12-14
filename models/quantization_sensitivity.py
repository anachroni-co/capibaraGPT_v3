"""Reference sensitivity metrics; thresholds are caller-defined, not calibrated."""
from dataclasses import dataclass
import numpy as np
from models.weight_quantization import candidate_bits, quantize_weight, dequantize_weight, storage_bytes

@dataclass(frozen=True)
class TensorMetrics:
    mse: float
    relative_rmse: float
    cosine: float
    max_error: float

def tensor_metrics(reference, candidate):
    a,b=np.asarray(reference,dtype=np.float64),np.asarray(candidate,dtype=np.float64)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected matching finite tensors")
    e=a-b
    mse=float(np.mean(e*e))
    na,nb=np.linalg.norm(a.ravel()),np.linalg.norm(b.ravel())
    cosine=float(np.clip(np.sum(a*b)/(na*nb),-1,1)) if na and nb else float(na==nb)
    relative=float(np.sqrt(mse)/np.sqrt(np.mean(a*a))) if na else (0. if not nb else float("inf"))
    return TensorMetrics(mse,relative,cosine,float(np.max(np.abs(e))))

def choose_precision(path, weight, *, max_relative_rmse, min_cosine, group_size=64):
    if not np.isfinite(max_relative_rmse) or max_relative_rmse<0 or not -1<=min_cosine<=1:
        raise ValueError("Invalid thresholds")
    x=np.asarray(weight,dtype=np.float32)
    tensor_metrics(x,x)
    floor=candidate_bits(path)
    trials=[]
    for bits in (4,8):
        if bits<floor or x.ndim!=2:
            continue
        p=quantize_weight(x,bits=bits,group_size=group_size)
        metrics=tensor_metrics(x,dequantize_weight(p))
        trials.append((bits,metrics,storage_bytes(p)))
        if metrics.relative_rmse<=max_relative_rmse and metrics.cosine>=min_cosine and storage_bytes(p)<x.nbytes:
            return bits,trials
    return 32,trials

def language_metrics(reference, candidate, targets, mask):
    a,b=np.asarray(reference,dtype=np.float64),np.asarray(candidate,dtype=np.float64)
    t,m=np.asarray(targets),np.asarray(mask)
    if a.shape!=b.shape or a.ndim<2 or t.shape!=a.shape[:-1] or m.shape!=t.shape or m.dtype!=np.bool_ or t.dtype.kind not in "iu" or not m.any():
        raise ValueError("Invalid logits, targets or mask")
    a,b,t=a[m],b[m],t[m]
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(t<0) or np.any(t>=a.shape[-1]):
        raise ValueError("Invalid active logits or targets")
    def logsoftmax(x):
        x=x-x.max(axis=-1,keepdims=True)
        return x-np.log(np.exp(x).sum(axis=-1,keepdims=True))
    p,q=logsoftmax(a),logsoftmax(b)
    rows=np.arange(t.size)
    nll_a,nll_b=-p[rows,t].mean(),-q[rows,t].mean()
    return dict(tokens=int(t.size),kl=float(max(0.,np.mean(np.sum(np.exp(p)*(p-q),axis=-1)))),
                reference_nll=float(nll_a),candidate_nll=float(nll_b),
                delta_nll=float(nll_b-nll_a),top1_agreement=float(np.mean(a.argmax(-1)==b.argmax(-1))))

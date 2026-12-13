"""Reference validation on identical teacher-forced tokens; no calibrated quality claims."""
import time
import resource
import sys
import numpy as np
from models.quantization_sensitivity import language_metrics

def memory_sample():
    rss=None
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss=int(line.split()[1])*1024
                    break
    except OSError:
        pass
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"rss_bytes":rss,"process_peak_bytes":int(peak*(1 if sys.platform=="darwin" else 1024))}

def evaluate(reference,candidate,tokens,*,migration=None):
    """Reset both sessions; migration(candidate, position) runs before candidate step.
    Peak RSS is process-wide, not attributable to a single runtime.
    """
    ids=np.asarray(tokens)
    if reference is candidate or ids.ndim!=2 or ids.shape[1]<2 or ids.shape[0]!=reference.batch or reference.batch!=candidate.batch:
        raise ValueError("Expected distinct runtimes and matching token sequences")
    if ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=min(reference.vocab,candidate.vocab)):
        raise ValueError("Invalid token IDs")
    reference.reset()
    candidate.reset()
    totals={}
    before=memory_sample()
    elapsed=0.
    for i in range(ids.shape[1]-1):
        a=reference.step(ids[:,i])
        start=time.perf_counter()
        if migration is not None: migration(candidate,i)
        b=candidate.step(ids[:,i])
        elapsed+=time.perf_counter()-start
        m=language_metrics(a,b,ids[:,i+1],np.ones(ids.shape[0],bool))
        for key,value in m.items():
            totals[key]=totals.get(key,0)+value*(1 if key=="tokens" else m["tokens"])
    n=totals["tokens"]
    return {"quality":{k:v if k=="tokens" else v/n for k,v in totals.items()},
            "candidate_seconds":elapsed,"candidate_tokens_per_second":n/max(elapsed,1e-12),
            "memory_before":before,"memory_after":memory_sample(),
            "reference_logical":reference.logical_bytes(),"candidate_logical":candidate.logical_bytes(),
            "requantizations":candidate.requantizations}

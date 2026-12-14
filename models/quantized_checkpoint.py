"""Offline parameter bundle, not a training-resume checkpoint."""
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping
import numpy as np
from models.weight_quantization import PackedWeight, candidate_bits, quantize_weight, dequantize_weight

def _digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda: f.read(1<<20),b""):
            h.update(chunk)
        return h.hexdigest()

def save_checkpoint(directory, params, *, model_config, source_revision, group_size=64, default_bits=4, precision_policy=None):
    if not source_revision or default_bits not in (4,8) or group_size<=0 or group_size%2:
        raise ValueError("Invalid checkpoint policy")
    metadata=json.loads(json.dumps(model_config,allow_nan=False))
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    entries=[]
    def visit(tree,prefix=()):
        for key,value in sorted(tree.items()):
            if not isinstance(key,str) or not key or "/" in key:
                raise ValueError("Invalid parameter key")
            path=prefix+(key,)
            if isinstance(value,Mapping):
                visit(value,path)
                continue
            x=np.asarray(value,dtype=np.float32)
            if not x.size or not np.isfinite(x).all():
                raise ValueError("Invalid parameter")
            bits=candidate_bits("/".join(path),default=default_bits) if x.ndim==2 else 32
            if precision_policy is not None and bits != 32:
                selected = precision_policy("/".join(path), x)
                if selected not in (4,8,32) or selected < bits:
                    raise ValueError("Precision policy violates minimum precision")
                bits = selected
            name=f"{len(entries):08d}.npz"
            target=root/name
            if bits==32:
                np.savez(target,value=x)
            else:
                p=quantize_weight(x,bits=bits,group_size=group_size)
                np.savez(target,codes=p.codes,scales=p.scales)
            entries.append(dict(path=list(path),shape=list(x.shape),bits=bits,file=name,sha256=_digest(target)))
    visit(params)
    if not entries:
        raise ValueError("Empty checkpoint")
    manifest=dict(version=1,source_revision=source_revision,model_config=metadata,group_size=group_size,entries=entries)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    return root

def load_checkpoint(directory, *, packed=False):
    root=Path(directory)
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    g=m["group_size"]
    if m["version"]!=1 or type(g)!=int or g<=0 or g%2:
        raise ValueError("Unsupported checkpoint")
    params={}
    for i,e in enumerate(m["entries"]):
        name=f"{i:08d}.npz"
        if e["file"]!=name or _digest(root/name)!=e["sha256"]:
            raise ValueError("Checkpoint integrity failure")
        shape=tuple(e["shape"])
        bits=e["bits"]
        if any(type(s)!=int or s<=0 for s in shape):
            raise ValueError("Invalid shape")
        with np.load(root/name,allow_pickle=False) as data:
            if bits==32:
                x=data["value"]
                if x.dtype!=np.float32:
                    raise ValueError("Invalid FP32 tensor")
            elif bits in (4,8) and len(shape)==2:
                groups=(shape[1]+g-1)//g
                c,s=data["codes"],data["scales"]
                if c.shape!=(shape[0],groups,g*bits//8) or c.dtype!=(np.uint8 if bits==4 else np.int8) or s.shape!=(shape[0],groups,1) or s.dtype!=np.float32 or not np.isfinite(s).all() or np.any(s<=0):
                    raise ValueError("Invalid packed tensor")
                x=PackedWeight(c,s,shape,bits,g) if packed else dequantize_weight(PackedWeight(c,s,shape,bits,g))
            else:
                raise ValueError("Invalid precision")
        if x.shape!=shape or (not isinstance(x,PackedWeight) and not np.isfinite(x).all()):
            raise ValueError("Invalid reconstructed tensor")
        path=e["path"]
        if not path or any(not isinstance(k,str) or not k or "/" in k for k in path):
            raise ValueError("Invalid parameter path")
        tree=params
        for key in path[:-1]:
            tree=tree.setdefault(key,{})
            if not isinstance(tree,dict):
                raise ValueError("Conflicting path")
        if path[-1] in tree:
            raise ValueError("Duplicate parameter")
        tree[path[-1]]=x
    if not params:
        raise ValueError("Empty checkpoint")
    return params,m

"""Trusted local deployment bundle; no TensorFlow import on inference path."""
import hashlib
import json
from pathlib import Path
import numpy as np
from models.weight_quantization import PackedWeight
from models.quantized_checkpoint import load_checkpoint
from models.quantized_dense import dense
from models.litert_quantized_dense import export_packed_dense,run_packed_dense

def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda: f.read(1<<20),b""):
            h.update(chunk)
        return h.hexdigest()

def projection_keys(params,batch):
    keys=set()
    def visit(tree):
        for name,value in tree.items():
            if isinstance(value,dict):
                visit(value)
            elif name=="kernel" and isinstance(value,PackedWeight):
                keys.add((batch,*value.shape,value.bits,value.group_size))
    visit(params)
    return sorted(keys)

def export_bundle(directory,checkpoint,*,batch=1,row_block=128):
    if batch<=0 or row_block<=0: raise ValueError("Invalid export settings")
    params,_=load_checkpoint(checkpoint,packed=True)
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    entries=[]
    for i,key in enumerate(projection_keys(params,batch)):
        b,r,c,bits,g=key
        name=f"projection_{i:05d}.tflite"
        path=export_packed_dense(root/name,batch=b,rows=r,cols=c,bits=bits,group_size=g,row_block=row_block)
        entries.append(dict(key=list(key),file=name,sha256=digest(path)))
    manifest=dict(version=1,batch=batch,row_block=row_block,checkpoint_sha256=digest(Path(checkpoint)/"manifest.json"),entries=entries)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return root

def lightweight_interpreter():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    return Interpreter

class PrecompiledDenseBackend:
    def __init__(self,directory,checkpoint,*,interpreter_factory=None):
        root=Path(directory)
        m=json.loads((root/"manifest.json").read_text())
        if m["version"]!=1 or m["checkpoint_sha256"]!=digest(Path(checkpoint)/"manifest.json"):
            raise ValueError("Bundle checkpoint mismatch")
        self.batch=m["batch"]
        self.factory=interpreter_factory
        self.artifacts={}
        self.runners={}
        for i,e in enumerate(m["entries"]):
            name=f"projection_{i:05d}.tflite"
            key=tuple(e["key"])
            if e["file"]!=name or key in self.artifacts or digest(root/name)!=e["sha256"]:
                raise ValueError("Bundle integrity failure")
            self.artifacts[key]=(root/name,e["sha256"])

    def __call__(self,x,kernel,bias=None):
        if not isinstance(kernel,PackedWeight): return dense(x,kernel,bias)
        x=np.asarray(x,np.float32)
        r,c=kernel.shape
        if x.ndim<1 or x.shape[-1]!=r: raise ValueError("Invalid input")
        flat=x.reshape(-1,r)
        key=(len(flat),r,c,kernel.bits,kernel.group_size)
        if key not in self.artifacts: raise ValueError("Missing precompiled projection")
        if key not in self.runners:
            path,expected=self.artifacts[key]
            data=path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected: raise ValueError("Bundle integrity failure")
            factory=self.factory or lightweight_interpreter()
            obj=factory(model_content=data)
            obj.allocate_tensors()
            self.runners[key]=(obj,obj.get_signature_runner())
        return run_packed_dense(self.runners[key][1],flat,kernel,bias).reshape(x.shape[:-1]+(c,))

def load_runtime(directory,checkpoint,*,capacity=None,sliding=False,interpreter_factory=None):
    from models.quantized_runtime import QuantizedHybridRuntime
    backend=PrecompiledDenseBackend(directory,checkpoint,interpreter_factory=interpreter_factory)
    return QuantizedHybridRuntime.from_checkpoint(checkpoint,batch=backend.batch,capacity=capacity,sliding=sliding,dense_backend=backend)

"""Host-orchestrated LiteRT projections, not a monolithic model export."""
from pathlib import Path
import tempfile
import numpy as np
from models.weight_quantization import PackedWeight
from models.quantized_dense import dense
from models.litert_quantized_dense import export_packed_dense, run_packed_dense

class LiteRTDenseBackend:
    def __init__(self, *, row_block=128):
        if row_block<=0: raise ValueError("Invalid block")
        self.row_block=row_block
        self.runners={}
    def __call__(self,x,kernel,bias=None):
        if not isinstance(kernel,PackedWeight):
            return dense(x,kernel,bias)
        import tensorflow as tf
        x=np.asarray(x,np.float32)
        rows,cols=kernel.shape
        if x.ndim<1 or x.shape[-1]!=rows: raise ValueError("Invalid input")
        flat=x.reshape(-1,rows)
        key=(len(flat),rows,cols,kernel.bits,kernel.group_size)
        if key not in self.runners:
            with tempfile.TemporaryDirectory() as root:
                path=export_packed_dense(Path(root)/"dense.tflite",batch=len(flat),rows=rows,cols=cols,bits=kernel.bits,group_size=kernel.group_size,row_block=self.row_block)
                interpreter=tf.lite.Interpreter(model_content=path.read_bytes())
                interpreter.allocate_tensors()
                self.runners[key]=(interpreter,interpreter.get_signature_runner())
        out=run_packed_dense(self.runners[key][1],flat,kernel,bias)
        return out.reshape(x.shape[:-1]+(cols,))
    def clear(self):
        self.runners.clear()

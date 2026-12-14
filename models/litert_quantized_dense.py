"""Experimental builtins-only projection with packed weights as runtime inputs.

No claim of native integer matmul or delegate acceleration.
"""
from pathlib import Path
import numpy as np
from models.weight_quantization import PackedWeight

def export_packed_dense(path, *, batch, rows, cols, bits=4, group_size=64, row_block=128):
    import tensorflow as tf
    g=group_size
    if min(batch,rows,cols,g,row_block)<=0 or g%2 or bits not in (4,8):
        raise ValueError("Invalid dimensions")
    groups=(cols+g-1)//g
    dtype=tf.uint8 if bits==4 else tf.int8
    @tf.function(input_signature=[
        tf.TensorSpec((batch,rows),tf.float32,name="x"),
        tf.TensorSpec((rows,groups,g*bits//8),dtype,name="codes"),
        tf.TensorSpec((rows,groups,1),tf.float32,name="scales"),
        tf.TensorSpec((cols,),tf.float32,name="bias")])
    def step(x,codes,scales,bias):
        def body(i,out):
            start=i*row_block
            end=tf.minimum(start+row_block,rows)
            c=tf.cast(codes[start:end],tf.int32)
            if bits==4:
                lo=tf.math.floormod(c,16)
                hi=tf.math.floordiv(c,16)
                c=tf.reshape(tf.stack([lo,hi],axis=-1),(-1,groups,g))-8
            w=tf.reshape(tf.cast(c,tf.float32)*scales[start:end],(-1,groups*g))[:,:cols]
            return i+1,out+tf.matmul(x[:,start:end],w)
        _,out=tf.while_loop(lambda i,out:i<(rows+row_block-1)//row_block,body,
                            (tf.constant(0),tf.zeros((batch,cols),tf.float32)),parallel_iterations=1)
        return {"output":out+bias}
    module=tf.Module()
    module.step=step
    converter=tf.lite.TFLiteConverter.from_concrete_functions([step.get_concrete_function()],module)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    Path(path).write_bytes(converter.convert())
    return Path(path)

def run_packed_dense(runner,x,weight,bias=None):
    if not isinstance(weight,PackedWeight):
        raise TypeError("Expected packed weight")
    x=np.asarray(x,np.float32)
    b=np.zeros(weight.shape[1],np.float32) if bias is None else np.asarray(bias,np.float32)
    return runner(x=x,codes=weight.codes,scales=weight.scales,bias=b)["output"]

"""Standalone recurrent operator export; not a full model converter."""
from pathlib import Path

def export_recurrent_step(path, *, batch, dim, state_size):
    """Export a fixed-shape FP32 step using TFLite built-in operators only."""
    import tensorflow as tf
    if min(batch,dim,state_size)<=0:
        raise ValueError("Invalid export dimensions")
    def spec(shape,name,dtype=tf.float32):
        return tf.TensorSpec(shape,dtype,name=name)
    @tf.function(input_signature=[
        spec((batch,dim),"dt"),spec((dim,state_size),"a"),
        spec((batch,state_size),"b"),spec((batch,state_size),"c"),
        spec((batch,dim),"x"),spec((batch,dim,state_size),"state"),
        spec((batch,),"valid",tf.bool),spec((batch,),"reset",tf.bool)])
    def step(dt,a,b,c,x,state,valid,reset):
        decay=tf.exp(dt[...,None]*a)
        q=dt[...,None]*b[:,None,:]*x[...,None]
        decay=tf.where((valid & reset)[:,None,None],0.,decay)
        decay=tf.where(valid[:,None,None],decay,1.)
        q=tf.where(valid[:,None,None],q,0.)
        h=decay*state+q
        return {"output":tf.reduce_sum(h*c[:,None,:],axis=-1),"next_state":h}
    module=tf.Module()
    module.step=step
    converter=tf.lite.TFLiteConverter.from_concrete_functions([step.get_concrete_function()],module)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    artifact=converter.convert()
    Path(path).write_bytes(artifact)
    return Path(path)

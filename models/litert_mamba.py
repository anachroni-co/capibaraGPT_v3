"""Export one canonical Flax Mamba block for single-token FP32 inference."""
from pathlib import Path
import numpy as np

def export_mamba_block(path, params, *, batch, hidden_size, d_state, d_conv=4,
                       expand=2, rms_norm_eps=1e-5):
    import tensorflow as tf
    if min(batch,hidden_size,d_state,expand)<=0 or d_conv<2 or rms_norm_eps<=0:
        raise ValueError("Invalid block dimensions; convolution width must be >=2")
    h,n,k,d=hidden_size,d_state,d_conv,hidden_size*expand
    def weight(keys,shape):
        value=params
        for key in keys.split("/"):
            value=value[key]
        value=np.asarray(value,dtype=np.float32)
        if value.shape!=shape or not np.isfinite(value).all():
            raise ValueError("Invalid parameter: "+keys)
        return tf.constant(value)
    norm=weight("FlaxRMSNorm_0/scale",(h,))
    wi=weight("Dense_0/kernel",(h,2*d))
    wc=weight("conv_w",(k,1,d))[:,0,:]
    bc=weight("conv_b",(d,))
    wp=weight("Dense_1/kernel",(d,2*n+1))
    wd=weight("Dense_2/kernel",(1,d))
    bd=weight("Dense_2/bias",(d,))
    a=-tf.exp(weight("A_log",(d,n)))
    skip=weight("D",(d,))
    wo=weight("Dense_3/kernel",(d,h))
    @tf.function(input_signature=[
        tf.TensorSpec((batch,h),tf.float32,name="x"),
        tf.TensorSpec((batch,d,n),tf.float32,name="state"),
        tf.TensorSpec((batch,k-1,d),tf.float32,name="history"),
        tf.TensorSpec((batch,),tf.bool,name="valid"),
        tf.TensorSpec((batch,),tf.bool,name="reset")])
    def step(x,state,history,valid,reset):
        normalized=norm*x/tf.sqrt(tf.reduce_mean(x*x,axis=-1,keepdims=True)+rms_norm_eps)
        u,z=tf.split(tf.matmul(normalized,wi),2,axis=-1)
        u=tf.where(valid[:,None],u,0.)
        clear=(valid & reset)[:,None,None]
        history=tf.where(clear,0.,history)
        window=tf.concat([history,u[:,None,:]],axis=1)
        conv=tf.reduce_sum(window*wc,axis=1)+bc
        history=tf.where(valid[:,None,None],window[:,1:,:],history)
        conv=tf.nn.silu(tf.where(valid[:,None],conv,0.))
        raw,b,c=tf.split(tf.matmul(conv,wp),[1,n,n],axis=-1)
        dt=tf.nn.softplus(tf.matmul(raw,wd)+bd)
        decay=tf.where(clear,0.,tf.exp(dt[...,None]*a))
        decay=tf.where(valid[:,None,None],decay,1.)
        q=tf.where(valid[:,None,None],dt[...,None]*b[:,None,:]*conv[...,None],0.)
        state=decay*state+q
        y=tf.reduce_sum(state*c[:,None,:],axis=-1)+conv*skip
        out=tf.matmul(y*tf.nn.silu(z),wo)+x
        return {"output":tf.where(valid[:,None],out,0.),"next_state":state,"next_history":history}
    module=tf.Module()
    module.step=step
    converter=tf.lite.TFLiteConverter.from_concrete_functions([step.get_concrete_function()],module)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    Path(path).write_bytes(converter.convert())
    return Path(path)

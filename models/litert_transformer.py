"""FP32 single-token transformer export; caller must enforce position bounds."""
from pathlib import Path
import numpy as np

def export_transformer_block(path,params,*,batch,hidden_size,num_heads,intermediate_size,
                             capacity,max_seq_len,num_kv_heads=None,mla_rank=None,
                             sliding=False,rms_norm_eps=1e-5):
    import tensorflow as tf
    h,H,I,T=hidden_size,num_heads,intermediate_size,capacity
    if min(batch,h,H,I,T,max_seq_len)<=0 or T>max_seq_len or h%H or (h//H)%2 or rms_norm_eps<=0:
        raise ValueError("Invalid dimensions")
    D=h//H
    K=H if num_kv_heads is None else num_kv_heads
    if K<=0 or H%K or (mla_rank is not None and (mla_rank<=0 or num_kv_heads is not None)):
        raise ValueError("Invalid attention configuration")
    def w(tree,key,shape):
        for part in key.split("/"):
            tree=tree[part]
        a=np.asarray(tree,dtype=np.float32)
        if a.shape!=shape or not np.isfinite(a).all():
            raise ValueError("Invalid parameter "+key)
        return tf.constant(a)
    latent=mla_rank is not None
    a=params["FlaxLatentAttention_0" if latent else "FlaxSlimAttention_0"]
    m=params["FlaxSlimMLP_0"]
    an=w(a,"FlaxRMSNorm_0/scale",(h,))
    mn=w(m,"FlaxRMSNorm_0/scale",(h,))
    mg,mu,mo=[w(m,f"Dense_{i}/kernel",shape) for i,shape in enumerate([(h,I),(h,I),(I,h)])]
    if latent:
        R=mla_rank
        down=w(a,"kv_down/kernel",(h,R))
        ln=w(a,"latent_norm/scale",(R,))
        qr=w(a,"q_rope/kernel",(h,h))
        kr=w(a,"k_rope/kernel",(h,D))
        qc=w(a,"q_content/kernel",(h,h))
        wk=w(a,"key_up",(R,H,D))
        wv=w(a,"value_up",(R,H,D))
        wo=w(a,"out/kernel",(h,h))
        shape1,shape2=(batch,1,T,R),(batch,1,T,D)
    else:
        qk,kk,vk,wo=[w(a,f"Dense_{i}/kernel",shape) for i,shape in enumerate([(h,h),(h,K*D),(h,K*D),(h,h)])]
        shape1=shape2=(batch,K,T,D)
    freq=1./(10000.**(np.arange(0,D,2,dtype=np.float32)/D))
    angles=np.arange(max_seq_len,dtype=np.float32)[:,None]*freq
    angles=np.concatenate([angles,angles],axis=-1)
    cos,sin=tf.constant(np.cos(angles)),tf.constant(np.sin(angles))
    def norm(x,s):
        return x*s/tf.sqrt(tf.reduce_mean(x*x,axis=-1,keepdims=True)+rms_norm_eps)
    def rope(x,p):
        l,r=tf.split(x,2,axis=-1)
        return x*tf.gather(cos,p)+tf.concat([-r,l],axis=-1)*tf.gather(sin,p)
    @tf.function(input_signature=[tf.TensorSpec((batch,h),tf.float32,name="x"),
        tf.TensorSpec(shape1,tf.float32,name="cache1"),tf.TensorSpec(shape2,tf.float32,name="cache2"),
        tf.TensorSpec((),tf.int32,name="position")])
    def step(x,cache1,cache2,position):
        u=norm(x,an)
        slot=position%T if sliding else position
        mask=tf.equal(tf.range(T),slot)[None,None,:,None]
        valid=tf.range(T)<=position
        if latent:
            c=norm(tf.matmul(u,down),ln)[:,None,None,:]
            k=rope(tf.matmul(u,kr),position)[:,None,None,:]
            cache1=tf.where(mask,c,cache1)
            cache2=tf.where(mask,k,cache2)
            q=tf.reshape(tf.matmul(u,qc),(batch,H,D))
            r=rope(tf.reshape(tf.matmul(u,qr),(batch,H,D)),position)
            q=tf.einsum("bhd,rhd->bhr",q,wk)
            scores=(tf.einsum("bhr,btr->bht",q,cache1[:,0])+tf.einsum("bhd,btd->bht",r,cache2[:,0]))*(2*D)**-.5
            weights=tf.nn.softmax(tf.where(valid,scores,-1e30))
            z=tf.einsum("bht,btr->bhr",weights,cache1[:,0])
            out=tf.einsum("bhr,rhd->bhd",z,wv)
        else:
            q=rope(tf.reshape(tf.matmul(u,qk),(batch,H,D)),position)
            k=rope(tf.reshape(tf.matmul(u,kk),(batch,K,D)),position)
            v=tf.reshape(tf.matmul(u,vk),(batch,K,D))
            cache1=tf.where(mask,k[:,:,None,:],cache1)
            cache2=tf.where(mask,v[:,:,None,:],cache2)
            q=tf.reshape(q,(batch,K,H//K,D))
            scores=tf.einsum("bkgd,bktd->bkgt",q,cache1)*D**-.5
            weights=tf.nn.softmax(tf.where(valid,scores,-1e30))
            out=tf.einsum("bkgt,bktd->bkgd",weights,cache2)
        x=x+tf.matmul(tf.reshape(out,(batch,h)),wo)
        u=norm(x,mn)
        x=x+tf.matmul(tf.nn.silu(tf.matmul(u,mg))*tf.matmul(u,mu),mo)
        return {"output":x,"next_cache1":cache1,"next_cache2":cache2,"next_position":position+1}
    module=tf.Module()
    module.step=step
    converter=tf.lite.TFLiteConverter.from_concrete_functions([step.get_concrete_function()],module)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    Path(path).write_bytes(converter.convert())
    return Path(path)

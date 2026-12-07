"""Experimental modular FP32 LiteRT bundle; trusted local artifacts only."""
import json
from pathlib import Path
import numpy as np
from models.litert_mamba import export_mamba_block
from models.litert_transformer import export_transformer_block

def export_backbone(directory,model,params,*,batch=1,capacity=None,sliding=False):
    import tensorflow as tf
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    h,v=model.hidden_size,model.vocab_size
    T=model.max_seq_len if capacity is None else capacity
    if batch<=0 or not 0<T<=model.max_seq_len or np.dtype(model.dtype)!=np.dtype("float32"):
        raise ValueError("Expected FP32 model and valid capacity")
    def weight(value,shape):
        a=np.asarray(value,dtype=np.float32)
        if a.shape!=shape or not np.isfinite(a).all():
            raise ValueError("Invalid backbone parameter")
        return tf.constant(a)
    emb=weight(params["embed"]["embedding"],(v,h))
    norm=weight(params["norm"]["scale"],(h,))
    head=tf.transpose(emb) if model.tie_embeddings else weight(params["lm_head"]["kernel"],(h,v))
    def save(fn,name):
        module=tf.Module()
        module.step=fn
        converter=tf.lite.TFLiteConverter.from_concrete_functions([fn.get_concrete_function()],module)
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
        (root/name).write_bytes(converter.convert())
    @tf.function(input_signature=[tf.TensorSpec((batch,),tf.int32,name="tokens")])
    def embed(tokens):
        return {"output":tf.gather(emb,tokens)}
    @tf.function(input_signature=[tf.TensorSpec((batch,h),tf.float32,name="x")])
    def logits(x):
        x=x*norm/tf.sqrt(tf.reduce_mean(x*x,axis=-1,keepdims=True)+model.rms_norm_eps)
        return {"output":tf.matmul(x,head)}
    save(embed,"embed.tflite")
    save(logits,"head.tflite")
    layers=[]
    for i in range(model.num_layers):
        ssm=i in model.ssm_layers if model.ssm_layers is not None else model.mamba_every_n>0 and i%model.mamba_every_n==1%model.mamba_every_n
        name=f"layer_{i}.tflite"
        if ssm:
            d=h*model.mamba_expand
            export_mamba_block(root/name,params[f"mamba_{i}"],batch=batch,hidden_size=h,d_state=model.mamba_d_state,d_conv=model.mamba_d_conv,expand=model.mamba_expand,rms_norm_eps=model.rms_norm_eps)
            shapes=[[batch,d,model.mamba_d_state],[batch,model.mamba_d_conv-1,d]]
        else:
            D=h//model.num_heads
            K=model.num_kv_heads or model.num_heads
            shapes=[[batch,1,T,model.mla_rank],[batch,1,T,D]] if model.mla_rank is not None else [[batch,K,T,D]]*2
            export_transformer_block(root/name,params[f"transformer_{i}"],batch=batch,hidden_size=h,num_heads=model.num_heads,intermediate_size=model.intermediate_size,capacity=T,max_seq_len=model.max_seq_len,num_kv_heads=model.num_kv_heads,mla_rank=model.mla_rank,sliding=sliding,rms_norm_eps=model.rms_norm_eps)
        layers.append({"file":name,"ssm":ssm,"shapes":shapes})
    manifest={"version":1,"batch":batch,"vocab":v,"capacity":T,"max_seq_len":model.max_seq_len,"sliding":sliding,"layers":layers,"dtype":"float32"}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return root

class BackboneRuntime:
    """Single session, deterministic unpadded decode; not thread safe."""
    def __init__(self,directory):
        import tensorflow as tf
        root=Path(directory)
        self.manifest=json.loads((root/"manifest.json").read_text())
        m=self.manifest
        if m["version"]!=1 or m["dtype"]!="float32":
            raise ValueError("Unsupported bundle")
        self.interpreters=[]
        def load(name):
            obj=tf.lite.Interpreter(model_path=str(root/name))
            obj.allocate_tensors()
            self.interpreters.append(obj)
            return obj.get_signature_runner()
        self.embed=load("embed.tflite")
        self.head=load("head.tflite")
        self.layers=[load(x["file"]) for x in m["layers"]]
        self.reset()
    def reset(self):
        self.position=0
        self.states=[tuple(np.zeros(s,np.float32) for s in x["shapes"]) for x in self.manifest["layers"]]
    def step(self,tokens):
        m=self.manifest
        tokens=np.asarray(tokens)
        if tokens.shape!=(m["batch"],) or tokens.dtype.kind not in "iu" or np.any(tokens<0) or np.any(tokens>=m["vocab"]):
            raise ValueError("Invalid token IDs")
        limit=m["max_seq_len"] if m["sliding"] else m["capacity"]
        if self.position>=limit:
            raise ValueError("Context capacity exceeded")
        x=self.embed(tokens=tokens.astype(np.int32))["output"]
        next_states=[]
        for run,layer,(a,b) in zip(self.layers,m["layers"],self.states):
            if layer["ssm"]:
                result=run(x=x,state=a,history=b,valid=np.ones(m["batch"],bool),reset=np.zeros(m["batch"],bool))
                next_states.append((result["next_state"],result["next_history"]))
            else:
                result=run(x=x,cache1=a,cache2=b,position=np.int32(self.position))
                next_states.append((result["next_cache1"],result["next_cache2"]))
            x=result["output"]
        logits=self.head(x=x)["output"]
        self.states=next_states
        self.position+=1
        return logits

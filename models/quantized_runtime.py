"""Single-session CPU reference runtime; configuration uses canonical backbone fields."""
import numpy as np
from models.quantized_checkpoint import load_checkpoint
from models.quantized_dense import dense
from models.quantized_mamba import QuantizedMamba
from models.quantized_transformer import QuantizedTransformer
from models.weight_quantization import PackedWeight,dequantize_weight,storage_bytes

def embedding_rows(w,ids):
    if isinstance(w,PackedWeight):
        return dequantize_weight(PackedWeight(w.codes[ids],w.scales[ids],(len(ids),w.shape[1]),w.bits,w.group_size))
    return w[ids]

def tied_logits(x,w,block=128):
    if not isinstance(w,PackedWeight):
        return x@w.T
    out=np.empty((x.shape[0],w.shape[0]),np.float32)
    for i in range(0,w.shape[0],block):
        j=min(i+block,w.shape[0])
        out[:,i:j]=x@embedding_rows(w,np.arange(i,j)).T
    return out

class QuantizedHybridRuntime:
    def __init__(self,params,config,*,batch=1,capacity=None,sliding=False,dense_backend=dense,cache_bits=0,block_size=64):
        if cache_bits not in (0,4,8): raise ValueError('Invalid cache precision')
        self.cache_bits=cache_bits
        self.params=params
        self.dense_backend=dense_backend
        self.config=dict(config)
        c=self.config
        h,v,L=c["hidden_size"],c["vocab_size"],c["num_layers"]
        self.batch,self.vocab,self.h=batch,v,h
        self.limit=c["max_seq_len"]
        self.capacity=self.limit if capacity is None else capacity
        self.sliding=sliding
        self.eps=c.get("rms_norm_eps",1e-5)
        if min(batch,h,v,L,self.capacity)<=0 or self.capacity>self.limit or not np.isfinite(self.eps) or self.eps<=0:
            raise ValueError("Invalid runtime configuration")
        self.embedding=params["embed"]["embedding"]
        self.norm=np.asarray(params["norm"]["scale"],np.float32)
        self.tied=c.get("tie_embeddings",False)
        self.head=None if self.tied else params["lm_head"]["kernel"]
        if self.embedding.shape!=(v,h) or self.norm.shape!=(h,) or (self.head is not None and self.head.shape!=(h,v)):
            raise ValueError("Invalid backbone parameter shapes")
        schedule=c.get("ssm_layers")
        n=c.get("mamba_every_n",0)
        if schedule is not None and (len(set(schedule))!=len(schedule) or any(i<0 or i>=L for i in schedule)):
            raise ValueError("Invalid SSM schedule")
        self.layers=[]
        for i in range(L):
            ssm=i in schedule if schedule is not None else n>0 and i%n==1%n
            if ssm:
                layer=QuantizedMamba(params[f"mamba_{i}"],hidden_size=h,d_state=c.get("mamba_d_state",64),d_conv=c.get("mamba_d_conv",4),expand=c.get("mamba_expand",2),rms_norm_eps=self.eps,dense_backend=dense_backend)
            else:
                layer=QuantizedTransformer(params[f"transformer_{i}"],hidden_size=h,num_heads=c["num_heads"],capacity=self.capacity,max_seq_len=self.limit,num_kv_heads=c.get("num_kv_heads"),mla_rank=c.get("mla_rank"),sliding=sliding,rms_norm_eps=self.eps,dense_backend=dense_backend,cache_bits=cache_bits,block_size=block_size)
            self.layers.append(layer)
        self.reset()

    @classmethod
    def from_checkpoint(cls,directory,**kwargs):
        params,manifest=load_checkpoint(directory,packed=True)
        return cls(params,manifest["model_config"],**kwargs)

    def reset(self):
        self.states=[layer.init_state(self.batch) for layer in self.layers]
        self.position=0

    def step(self,tokens):
        ids=np.asarray(tokens)
        if ids.shape!=(self.batch,) or ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=self.vocab):
            raise ValueError("Invalid token IDs")
        if self.position>= (self.limit if self.sliding else self.capacity):
            raise ValueError("Context capacity exceeded")
        x=embedding_rows(self.embedding,ids)
        states=[]
        for layer,state in zip(self.layers,self.states):
            x,state=layer.step(x,state)
            states.append(state)
        x=x*self.norm/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+self.eps)
        logits=tied_logits(x,self.embedding) if self.tied else self.dense_backend(x,self.head)
        self.states=states
        self.position+=1
        return logits

    def prefill(self,tokens):
        ids=np.asarray(tokens)
        if ids.ndim!=2 or ids.shape[0]!=self.batch or not ids.shape[1] or ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=self.vocab):
            raise ValueError("Invalid prompt")
        if self.position+ids.shape[1]>(self.limit if self.sliding else self.capacity):
            raise ValueError("Context capacity exceeded")
        for t in ids.T:
            logits=self.step(t)
        return logits

    def generate(self,prompt,max_new_tokens):
        if type(max_new_tokens)!=int or max_new_tokens<=0:
            raise ValueError("Invalid generation length")
        ids=np.asarray(prompt)
        if ids.ndim!=2 or self.position+ids.shape[1]+max_new_tokens-1>(self.limit if self.sliding else self.capacity):
            raise ValueError("Context capacity exceeded")
        logits=self.prefill(ids)
        result=[]
        for i in range(max_new_tokens):
            token=logits.argmax(-1)
            result.append(token)
            if i+1<max_new_tokens:
                logits=self.step(token)
        return np.stack(result,axis=1)

    def logical_bytes(self):
        def size(x):
            if isinstance(x,PackedWeight): return storage_bytes(x)
            if isinstance(x,dict): return sum(map(size,x.values()))
            if isinstance(x,(tuple,list)): return sum(map(size,x))
            return x.nbytes if isinstance(x,np.ndarray) else 0
        return {"parameters":size(self.params),"cache":size(self.states)}

    def plan_memory(self,budget_bytes,*,target_window,min_window=1,allow_sliding=False,reserve_bytes=0):
        """Logical persistent budget only; FP32 cache in this backend."""
        if self.cache_bits: raise ValueError("Compressed cache planning requires precision migration support")
        from models.cama_policy import select_policy
        if reserve_bytes<0 or target_window>self.limit:
            raise ValueError("Invalid memory request")
        fixed=self.logical_bytes()["parameters"]+reserve_bytes
        slope=0
        for layer,state in zip(self.layers,self.states):
            if isinstance(layer,QuantizedTransformer):
                slope+=sum(a.nbytes//self.capacity for a in state[:2])
            else:
                fixed+=sum(a.nbytes for a in state)
        return select_policy(lambda capacity,bits: fixed+slope*capacity,budget_bytes,
                             target_window=target_window,min_window=min_window,
                             allowed_bits=(0,),allow_sliding=allow_sliding)

    def apply_memory_policy(self,policy,*,allow_eviction=False,allow_requantization=False,migration_block=64):
        """Transactional migration; old and new persistent buffers coexist until commit."""
        from copy import copy
        from models.cache_quantization import QuantizedBuffer,quantize,dequantize
        if policy.bits not in (0,4,8) or not 0<policy.capacity<=self.limit or migration_block<=0:
            raise ValueError("Unsupported memory policy")
        if policy.bits!=self.cache_bits and policy.bits!=0 and self.position and not allow_requantization:
            raise ValueError("Requantization requires consent")
        if not policy.sliding and self.position>policy.capacity:
            raise ValueError("Fixed cache cannot hold position")
        start=max(0,self.position-self.capacity) if self.sliding else 0
        keep=max(start,self.position-policy.capacity)
        if keep>start and not allow_eviction:
            raise ValueError("Eviction requires consent")
        if start and (not policy.sliding or policy.capacity>self.capacity):
            raise ValueError("Cannot restore evicted history")
        new=[]
        layers=[]
        for layer,state in zip(self.layers,self.states):
            if not isinstance(layer,QuantizedTransformer):
                new.append(state)
                layers.append(layer)
                continue
            target=copy(layer)
            target.T=policy.capacity
            target.sliding=policy.sliding
            target.cache_bits=policy.bits
            buffers=target.init_state(self.batch)[:2]
            for a,b,width in zip(state[:2],buffers,(layer.R or layer.D,layer.D)):
                for offset in range(keep,self.position,migration_block):
                    positions=np.arange(offset,min(offset+migration_block,self.position))
                    src=positions%self.capacity if self.sliding else positions
                    dst=positions%policy.capacity if policy.sliding else positions
                    if self.cache_bits:
                        part=QuantizedBuffer(a.codes[:,:,src,:],a.scales[:,:,src,:])
                        if self.cache_bits==policy.bits:
                            b.codes[:,:,dst,:]=part.codes
                            b.scales[:,:,dst,:]=part.scales
                            continue
                        values=dequantize(part,self.cache_bits,width,np.float32)
                    else:
                        values=a[:,:,src,:]
                    if policy.bits:
                        q=quantize(values,policy.bits)
                        b.codes[:,:,dst,:]=q.codes
                        b.scales[:,:,dst,:]=q.scales
                    else:
                        b[:,:,dst,:]=values
            new.append((*buffers,state[2]))
            layers.append(target)
        self.states=new
        self.layers=layers
        self.capacity=policy.capacity
        self.sliding=policy.sliding
        self.cache_bits=policy.bits

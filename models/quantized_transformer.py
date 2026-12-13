"""Single-token NumPy reference with packed Dense weights and FP32 cache."""
import numpy as np
from models.quantized_dense import dense
from models.quantized_mamba import silu

class QuantizedTransformer:
    def __init__(self,params,*,hidden_size,num_heads,capacity,max_seq_len,num_kv_heads=None,mla_rank=None,sliding=False,rms_norm_eps=1e-5,dense_backend=dense):
        h,H=hidden_size,num_heads
        K=H if num_kv_heads is None else num_kv_heads
        if min(h,H,K,capacity,max_seq_len)<=0 or h%H or H%K or (h//H)%2 or capacity>max_seq_len or not np.isfinite(rms_norm_eps) or rms_norm_eps<=0:
            raise ValueError("Invalid attention configuration")
        if mla_rank is not None and (mla_rank<=0 or num_kv_heads is not None):
            raise ValueError("Invalid MLA configuration")
        self.project=lambda x,p: dense_backend(x,p['kernel'],p.get('bias'))
        self.h,self.H,self.K,self.D=h,H,K,h//H
        self.T,self.limit,self.sliding,self.R,self.eps=capacity,max_seq_len,sliding,mla_rank,rms_norm_eps
        self.a=params["FlaxLatentAttention_0" if mla_rank is not None else "FlaxSlimAttention_0"]
        self.m=params["FlaxSlimMLP_0"]
        self.freq=10000.**(-np.arange(0,self.D,2,dtype=np.float32)/self.D)

    def norm(self,x,scale):
        return x*np.asarray(scale,np.float32)/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+self.eps)

    def rope(self,x,p):
        angle=p*self.freq
        angle=np.concatenate((angle,angle))
        l,r=np.split(x,2,axis=-1)
        return x*np.cos(angle)+np.concatenate((-r,l),axis=-1)*np.sin(angle)

    def init_state(self,batch):
        if batch<=0: raise ValueError("Invalid batch")
        g=1 if self.R is not None else self.K
        return (np.zeros((batch,g,self.T,self.R or self.D),np.float32),
                np.zeros((batch,g,self.T,self.D),np.float32),0)

    def step(self,x,cache):
        x=np.asarray(x,np.float32)
        if x.ndim!=2 or x.shape[1]!=self.h or not x.shape[0]: raise ValueError("Invalid input")
        b=x.shape[0]
        k,v,p=cache
        g=1 if self.R is not None else self.K
        if k.shape!=(b,g,self.T,self.R or self.D) or v.shape!=(b,g,self.T,self.D) or k.dtype!=np.float32 or v.dtype!=np.float32:
            raise ValueError("Invalid cache")
        if not isinstance(p,(int,np.integer)) or p<0 or p>=self.limit or (not self.sliding and p>=self.T):
            raise ValueError("Position overflow")
        slot=p%self.T
        k,v=k.copy(),v.copy()
        a,m=self.a,self.m
        u=self.norm(x,a["FlaxRMSNorm_0"]["scale"])
        def proj(name): return self.project(u,a[name])
        if self.R is not None:
            k[:,0,slot]=self.norm(proj("kv_down"),a["latent_norm"]["scale"])
            v[:,0,slot]=self.rope(proj("k_rope"),p)
            q=proj("q_content").reshape(b,self.H,self.D)
            q=np.einsum("bhd,rhd->bhr",q,a["key_up"])
            r=self.rope(proj("q_rope").reshape(b,self.H,self.D),p)
            scores=(np.einsum("bhr,btr->bht",q,k[:,0])+np.einsum("bhd,btd->bht",r,v[:,0]))*(2*self.D)**-.5
        else:
            q=self.rope(proj("Dense_0").reshape(b,self.H,self.D),p).reshape(b,self.K,self.H//self.K,self.D)
            k[:,:,slot]=self.rope(proj("Dense_1").reshape(b,self.K,self.D),p)
            v[:,:,slot]=proj("Dense_2").reshape(b,self.K,self.D)
            scores=np.einsum("bkgd,bktd->bkgt",q,k)*self.D**-.5
        scores=np.where(np.arange(self.T)<=p,scores,-np.inf)
        w=np.exp(scores-scores.max(axis=-1,keepdims=True))
        w/=w.sum(axis=-1,keepdims=True)
        if self.R is not None:
            z=np.einsum("bht,btr->bhr",w,k[:,0])
            out=np.einsum("bhr,rhd->bhd",z,a["value_up"])
        else:
            out=np.einsum("bkgt,bktd->bkgd",w,v)
        x=x+self.project(out.reshape(b,self.h),a["out" if self.R is not None else "Dense_3"])
        u=self.norm(x,m["FlaxRMSNorm_0"]["scale"])
        x=x+self.project(silu(self.project(u,m["Dense_0"]))*self.project(u,m["Dense_1"]),m["Dense_2"])
        return x,(k,v,p+1)

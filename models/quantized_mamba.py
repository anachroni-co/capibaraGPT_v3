"""CPU reference Mamba step using packed input/output projections."""
import numpy as np
from models.quantized_dense import dense
from models.cpu_scan import recurrent_step
from models.weight_quantization import PackedWeight

def silu(x):
    return x * np.exp(-np.logaddexp(np.float32(0), -x))

class QuantizedMamba:
    def __init__(self, params, *, hidden_size, d_state, d_conv=4, expand=2, rms_norm_eps=1e-5,dense_backend=dense):
        h,n,k,d = hidden_size,d_state,d_conv,hidden_size*expand
        if min(h,n,k,d,expand)<=0 or not np.isfinite(rms_norm_eps) or rms_norm_eps<=0:
            raise ValueError("Invalid dimensions")
        self.project=lambda x,p: dense_backend(x,p['kernel'],p.get('bias'))
        self.h,self.n,self.k,self.d,self.eps = h,n,k,d,rms_norm_eps
        def weight(value,shape,packed=False):
            if isinstance(value,PackedWeight):
                if not packed or value.shape!=shape:
                    raise ValueError("Invalid packed parameter")
                return value
            a=np.asarray(value,dtype=np.float32)
            if a.shape!=shape or not np.isfinite(a).all():
                raise ValueError("Invalid parameter")
            return a
        self.norm=weight(params["FlaxRMSNorm_0"]["scale"],(h,))
        self.conv=weight(params["conv_w"],(k,1,d))[:,0,:]
        self.bias=weight(params["conv_b"],(d,))
        self.a=-np.exp(weight(params["A_log"],(d,n)))
        if not np.isfinite(self.a).all():
            raise ValueError("Invalid transition")
        self.skip=weight(params["D"],(d,))
        self.projections=[]
        for i,shape in enumerate(((h,2*d),(d,2*n+1),(1,d),(d,h))):
            p=params[f"Dense_{i}"]
            q={"kernel":weight(p["kernel"],shape,i in (0,3))}
            if i==2:
                q["bias"]=weight(p["bias"],(d,))
            elif "bias" in p:
                raise ValueError("Unexpected projection bias")
            self.projections.append(q)

    def init_state(self,batch):
        if batch<=0:
            raise ValueError("Invalid batch")
        return (np.zeros((batch,self.d,self.n),np.float32),
                np.zeros((batch,self.k-1,self.d),np.float32))

    def step(self,x,cache,valid=None,reset=None):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.h or x.shape[0]<=0:
            raise ValueError("Invalid input")
        batch=x.shape[0]
        state,history=cache
        if state.shape!=(batch,self.d,self.n) or history.shape!=(batch,self.k-1,self.d) or state.dtype!=np.float32 or history.dtype!=np.float32:
            raise ValueError("Invalid cache")
        valid=np.ones(batch,bool) if valid is None else np.asarray(valid,dtype=bool)
        reset=np.zeros(batch,bool) if reset is None else np.asarray(reset,dtype=bool)
        if valid.shape!=(batch,) or reset.shape!=(batch,):
            raise ValueError("Invalid mask")
        x=np.where(valid[:,None],x,0.)
        norm=self.norm*x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+self.eps)
        u,z=np.split(self.project(norm,self.projections[0]),2,axis=-1)
        u=np.where(valid[:,None],u,0.)
        history=np.where((valid&reset)[:,None,None],0.,history)
        window=np.concatenate((history,u[:,None,:]),axis=1)
        conv=np.sum(window*self.conv,axis=1,dtype=np.float32)+self.bias
        history=np.where(valid[:,None,None],window[:,1:,:],history)
        conv=silu(np.where(valid[:,None],conv,0.))
        raw,b,c=np.split(self.project(conv,self.projections[1]),[1,1+self.n],axis=-1)
        dt=np.logaddexp(np.float32(0),self.project(raw,self.projections[2]))
        y,state=recurrent_step(dt,self.a,b,c,conv,state,valid,reset)
        out=self.project((y+conv*self.skip)*silu(z),self.projections[3])+x
        return np.where(valid[:,None],out,0.),(state,history)

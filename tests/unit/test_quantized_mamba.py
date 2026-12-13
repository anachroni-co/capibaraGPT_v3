import numpy as np
import pytest
from models.quantized_mamba import QuantizedMamba
from models.weight_quantization import quantize_weight,dequantize_weight

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("k",[1,4])
def test_mamba_packed(bits,k):
    rng=np.random.default_rng(42)
    def w(*shape): return rng.normal(0,.1,shape).astype(np.float32)
    h,n,d=8,3,16
    p={"FlaxRMSNorm_0":{"scale":np.ones(h,np.float32)},
       "conv_w":w(k,1,d),"conv_b":w(d),"A_log":w(d,n),"D":w(d),
       "Dense_0":{"kernel":w(h,2*d)},"Dense_1":{"kernel":w(d,2*n+1)},
       "Dense_2":{"kernel":w(1,d),"bias":w(d)},"Dense_3":{"kernel":w(d,h)}}
    q=dict(p)
    for name in ("Dense_0","Dense_3"):
        packed=quantize_weight(p[name]["kernel"],bits=bits,group_size=8)
        q[name]={"kernel":packed}
        p[name]={"kernel":dequantize_weight(packed)}
    a,b=[QuantizedMamba(v,hidden_size=h,d_state=n,d_conv=k) for v in (p,q)]
    sa,sb=a.init_state(2),b.init_state(2)
    for t in range(8):
        x=w(2,h)
        valid=np.array([True,t%3!=0])
        reset=np.array([t==4,t==5])
        old=sb
        ya,sa=a.step(x,sa,valid,reset)
        yb,sb=b.step(x,sb,valid,reset)
        np.testing.assert_allclose(ya,yb,rtol=2e-5,atol=2e-6)
        for u,v,prev in zip(sa,sb,old):
            np.testing.assert_allclose(u,v,rtol=2e-5,atol=2e-6)
            np.testing.assert_array_equal(v[~valid],prev[~valid])
            assert v.dtype==np.float32
        fresh,fs=b.step(x,b.init_state(2),valid)
        active=valid&reset
        np.testing.assert_allclose(yb[active],fresh[active],atol=2e-6)
        for u,v in zip(sb,fs):
            np.testing.assert_allclose(u[active],v[active],atol=2e-6)


def test_scalar_recurrent_oracle():
    import math
    def a(x): return np.asarray(x,np.float32)
    p={"FlaxRMSNorm_0":{"scale":a([1])},"conv_w":a([[[.5]],[[1.]]]),
       "conv_b":a([.1]),"A_log":a([[0.]]),"D":a([.7]),
       "Dense_0":{"kernel":a([[1.,2.]])},"Dense_1":{"kernel":a([[.3,.4,.5]])},
       "Dense_2":{"kernel":a([[.6]]),"bias":a([.2])},"Dense_3":{"kernel":a([[.8]])}}
    m=QuantizedMamba(p,hidden_size=1,d_state=1,d_conv=2,expand=1)
    cache=m.init_state(1)
    h=prev=0.
    def s(x): return x/(1+math.exp(-x))
    for x,valid,reset in [(2.,True,False),(-1.,True,False),(9.,False,True),(3.,True,True),(1.,True,False)]:
        expected=0.
        if valid:
            if reset: h=prev=0.
            u=x/math.sqrt(x*x+1e-5)
            v=s(.5*prev+u+.1)
            dt=math.log1p(math.exp(.6*.3*v+.2))
            h=math.exp(-dt)*h+dt*.4*v*v
            expected=x+.8*(.5*v*h+.7*v)*s(2*u)
            prev=u
        y,cache=m.step(a([[x]]),cache,np.array([valid]),np.array([reset]))
        np.testing.assert_allclose(y,[[expected]],rtol=2e-6,atol=2e-6)
        np.testing.assert_allclose(cache[0],[[[h]]],atol=2e-6)
        np.testing.assert_allclose(cache[1],[[[prev]]],atol=2e-6)

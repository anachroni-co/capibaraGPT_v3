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

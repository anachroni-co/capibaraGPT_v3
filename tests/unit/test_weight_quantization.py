import numpy as np
import pytest
from models.weight_quantization import quantize_weight,dequantize_weight,storage_bytes,candidate_bits

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("width",[1,63,64,65,129])
def test_codec(bits,width):
    x=np.random.default_rng(42).normal(size=(3,width)).astype(np.float32)
    x[0]=0
    p=quantize_weight(x,bits=bits,group_size=64)
    y=dequantize_weight(p)
    bound=np.repeat(p.scales[...,0],64,axis=1)[:,:width]/2
    assert y.shape==x.shape
    assert np.all(np.abs(x-y)<=bound+1e-6)
    assert np.all(y[0]==0)
    assert storage_bytes(p)==3*((width+63)//64)*(64*bits//8+4)

def test_policy():
    for path in ["mamba_0/A_log","mamba_0/D","mamba_0/Dense_1/kernel","mamba_0/Dense_2/kernel","norm/scale","unknown/kernel"]:
        assert candidate_bits(path)==32
    assert candidate_bits("mamba_0/Dense_0/kernel")==4
    assert candidate_bits("transformer_1/FlaxSlimMLP_0/Dense_0/kernel")==4
    assert candidate_bits("embed/embedding")==8

def test_invalid():
    for x in [np.array([[np.nan]]),np.empty((0,2)),np.ones(3)]:
        with pytest.raises(ValueError):
            quantize_weight(x)

import numpy as np
import pytest
from models.weight_quantization import quantize_weight,dequantize_weight
from models.quantized_matmul import quantized_matmul

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("shape",[(1,1),(17,65),(129,131)])
@pytest.mark.parametrize("row_block",[8,128])
def test_matmul(bits,shape,row_block):
    rng=np.random.default_rng(42)
    w=rng.normal(size=shape).astype(np.float32)
    x=rng.normal(size=(2,3,shape[0])).astype(np.float32)
    bias=rng.normal(size=shape[1]).astype(np.float32)
    p=quantize_weight(w,bits=bits)
    np.testing.assert_allclose(quantized_matmul(x,p,row_block=row_block,bias=bias),
        x@dequantize_weight(p)+bias,atol=5e-5,rtol=5e-5)

def test_invalid():
    p=quantize_weight(np.ones((3,5),np.float32))
    with pytest.raises(ValueError):
        quantized_matmul(np.ones(4),p)
    with pytest.raises(ValueError):
        quantized_matmul(np.ones(3),p,row_block=0)

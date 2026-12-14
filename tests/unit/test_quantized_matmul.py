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


def test_manual_packed_matrix():
    from models.weight_quantization import PackedWeight
    # Rows decode to [-2, 1, 3] and [4, -2, 1].
    p=PackedWeight(np.array([[[0x96,0x8b]],[[0x6c,0x89]]],np.uint8),
                   np.array([[[2.]],[[.5]]],np.float32),(2,3),4,4)
    x=np.array([[3.,-2.]],np.float32)
    expected=np.array([[-16.,8.,17.]],np.float32)
    for block in (1,2,8):
        out=quantized_matmul(x,p,row_block=block)
        assert out.dtype==np.float32
        np.testing.assert_array_equal(out,expected)

def test_invalid_bias_and_packed_dtype():
    from dataclasses import replace
    p=quantize_weight(np.ones((3,5),np.float32))
    with pytest.raises(ValueError,match="bias"):
        quantized_matmul(np.ones(3),p,bias=np.ones(1))
    with pytest.raises(ValueError,match="dtype"):
        quantized_matmul(np.ones(3),replace(p,codes=p.codes.astype(np.int16)))

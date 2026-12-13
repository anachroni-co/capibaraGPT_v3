import numpy as np
import pytest
from models.cache_quantization import quantize,dequantize,logical_bytes

@pytest.mark.parametrize("bits,limit",[(4,7),(8,127)])
def test_exact_codes(bits,limit):
    x=np.array([[-limit,0,limit]],dtype=np.float32)
    q=quantize(x,bits)
    np.testing.assert_array_equal(q.scales,[[1.]])
    expected=[[0x81,0x8f]] if bits==4 else [[-127,0,127]]
    np.testing.assert_array_equal(q.codes,expected)
    np.testing.assert_array_equal(dequantize(q,bits,3,np.float32),x)
    assert logical_bytes(x.shape,bits)==q.codes.nbytes+q.scales.nbytes

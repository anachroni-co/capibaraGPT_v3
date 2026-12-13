import numpy as np
import pytest
from models.quantized_dense import dense_from_params, dense_storage_bytes
from models.weight_quantization import quantize_weight, dequantize_weight, storage_bytes

@pytest.mark.parametrize("bits",[4,8,32])
@pytest.mark.parametrize("shape",[(17,), (2,17), (2,3,17)])
@pytest.mark.parametrize("with_bias",[False,True])
def test_dense_dispatch(bits,shape,with_bias):
    rng=np.random.default_rng(42)
    w=rng.normal(size=(17,65)).astype(np.float32)
    x=rng.normal(size=shape).astype(np.float32)
    b=rng.normal(size=(65,)).astype(np.float32) if with_bias else None
    p=quantize_weight(w,bits=bits) if bits!=32 else w
    ref=dequantize_weight(p) if bits!=32 else w
    params={"kernel":p,"bias":b}
    expected=x@ref
    if b is not None:
        expected+=b
    np.testing.assert_allclose(dense_from_params(x,params,row_block=8),expected,rtol=2e-5,atol=2e-5)
    assert dense_storage_bytes(params)==(storage_bytes(p) if bits!=32 else w.nbytes)+(0 if b is None else b.nbytes)

@pytest.mark.parametrize("bits",[4,8,32])
def test_dense_invalid(bits):
    w=np.ones((17,65),np.float32)
    p=quantize_weight(w,bits=bits) if bits!=32 else w
    with pytest.raises(ValueError):
        dense_from_params(np.ones(16),{"kernel":p})
    with pytest.raises(ValueError):
        dense_from_params(np.ones(17),{"kernel":p,"bias":np.ones(64)})

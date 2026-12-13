import numpy as np
import pytest
import subprocess
import sys
from models.cache_quantization import quantize,dequantize,logical_bytes

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("width",[1,7,128])
def test_codec(bits,width):
    x=np.random.default_rng(42).normal(size=(2,3,5,width)).astype(np.float32)
    x[0]=0
    q=quantize(x,bits)
    y=dequantize(q,bits,width,np.float32)
    assert isinstance(y,np.ndarray)
    assert q.scales.dtype==np.float32
    assert q.codes.nbytes+q.scales.nbytes==logical_bytes(x.shape,bits)
    assert np.all(np.abs(x-y)<=q.scales/2+1e-6)
    np.testing.assert_array_equal(y[0],x[0])

@pytest.mark.parametrize("bits",[4,8])
def test_jax_parity(bits):
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    x=np.random.default_rng(7).normal(size=(2,3,7)).astype(np.float32)
    a=quantize(x,bits)
    b=jax.jit(lambda v:quantize(v,bits))(jnp.asarray(x))
    np.testing.assert_array_equal(a.codes,b.codes)
    np.testing.assert_allclose(a.scales,b.scales,rtol=1e-6)

def test_no_jax_import():
    subprocess.run([sys.executable,"-c","import sys; import numpy as np; from models.cache_quantization import quantize; quantize(np.ones((2,7)),4); assert 'jax' not in sys.modules"],check=True)

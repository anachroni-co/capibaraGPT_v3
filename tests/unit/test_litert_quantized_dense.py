import numpy as np
import pytest
tf=pytest.importorskip("tensorflow")
from models.litert_quantized_dense import export_packed_dense,run_packed_dense
from models.weight_quantization import quantize_weight,dequantize_weight

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("rows,cols",[(17,65),(9,7)])
def test_packed_dense(tmp_path,bits,rows,cols):
    rng=np.random.default_rng(42)
    w=quantize_weight(rng.normal(size=(rows,cols)).astype(np.float32),bits=bits,group_size=8)
    x=rng.normal(size=(2,rows)).astype(np.float32)
    b=rng.normal(size=cols).astype(np.float32)
    path=export_packed_dense(tmp_path/"dense.tflite",batch=2,rows=rows,cols=cols,bits=bits,group_size=8,row_block=8)
    interpreter=tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    run=interpreter.get_signature_runner()
    np.testing.assert_allclose(run_packed_dense(run,x,w,b),x@dequantize_weight(w)+b,rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(run_packed_dense(run,x,w),x@dequantize_weight(w),rtol=2e-5,atol=2e-5)

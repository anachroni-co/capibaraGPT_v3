import numpy as np
import pytest
tf=pytest.importorskip("tensorflow")
from models.litert_ssm import export_recurrent_step
from models.cpu_scan import recurrent_step

def test_litert_recurrent_roundtrip(tmp_path):
    path=export_recurrent_step(tmp_path/"step.tflite",batch=2,dim=7,state_size=5)
    interpreter=tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    run=interpreter.get_signature_runner()
    rng=np.random.default_rng(42)
    a=-np.ones((7,5),np.float32)
    state=np.zeros((2,7,5),np.float32)
    reference=state.copy()
    for t in range(5):
        dt=np.full((2,7),.1,np.float32)
        x=rng.normal(size=(2,7)).astype(np.float32)
        b,c=(rng.normal(size=(2,5)).astype(np.float32) for _ in range(2))
        valid=np.array([True,t!=2])
        reset=np.array([t==3,t==4])
        expected,reference=recurrent_step(dt,a,b,c,x,reference,valid,reset)
        result=run(dt=dt,a=a,b=b,c=c,x=x,state=state,valid=valid,reset=reset)
        state=result["next_state"]
        np.testing.assert_allclose(result["output"],expected,atol=2e-5,rtol=2e-5)
        np.testing.assert_allclose(state,reference,atol=2e-5,rtol=2e-5)

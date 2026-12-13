import numpy as np
import pytest
from models.cpu_scan import cpu_scan, recurrent_step, detect_cpu

def test_cpu_streaming():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2,7,5)).astype(np.float32)
    dt = np.full_like(x,.1)
    A = -np.ones((5,3),np.float32)
    B = C = rng.normal(size=(2,7,3)).astype(np.float32)
    valid = np.ones((2,7),bool)
    valid[:,2] = False
    reset = np.zeros_like(valid)
    reset[:,4] = True
    h = np.ones((2,5,3),np.float32)
    y,s = cpu_scan(dt,A,B,C,x,valid,initial_state=h,reset=reset)
    ys = []
    for t in range(7):
        z,h = recurrent_step(dt[:,t],A,B[:,t],C[:,t],x[:,t],h,valid[:,t],reset[:,t])
        ys.append(z)
    np.testing.assert_array_equal(y,np.stack(ys,axis=1))
    np.testing.assert_array_equal(s,h)
    assert s.dtype == np.float32
    assert detect_cpu().architecture

def test_cpu_jax_parity():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from models.selective_scan import selective_scan
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2,9,7)).astype(np.float32)
    dt = np.full_like(x,.2)
    A = -np.ones((7,5),np.float32)
    B = C = rng.normal(size=(2,9,5)).astype(np.float32)
    valid = rng.random((2,9))>.2
    reset = rng.random((2,9))>.7
    h = rng.normal(size=(2,7,5)).astype(np.float32)
    args = (dt,A,B,C,x,valid)
    actual = cpu_scan(*args,initial_state=h,reset=reset)
    expected = selective_scan(*(jnp.asarray(a) for a in args),initial_state=jnp.asarray(h),reset=jnp.asarray(reset))
    for a,b in zip(actual,expected):
        np.testing.assert_allclose(a,np.asarray(b),rtol=2e-5,atol=2e-5)


def test_arm_capabilities(monkeypatch):
    import models.cpu_scan as m
    monkeypatch.setattr(m.platform,"machine",lambda:"aarch64")
    monkeypatch.setattr(m.platform,"system",lambda:"Linux")
    monkeypatch.setattr(m,"_linux_arm_features",lambda:{"asimd","sve","sve2","asimddp","i8mm","bf16"})
    monkeypatch.setattr(m,"_sve_length",lambda:32)
    c=m.detect_cpu()
    assert c.neon and c.sve and c.sve2 and c.dotprod and c.i8mm and c.bf16
    assert c.sve_vector_bytes==32 and c.source=="auxv"

def test_arm_fallback(monkeypatch):
    import models.cpu_scan as m
    monkeypatch.setattr(m.platform,"machine",lambda:"arm64")
    monkeypatch.setattr(m.platform,"system",lambda:"Linux")
    def unavailable(): raise OSError()
    monkeypatch.setattr(m,"_linux_arm_features",unavailable)
    monkeypatch.setattr(m.Path,"read_text",lambda self:"Features: asimd sve\nFeatures: asimd\n")
    c=m.detect_cpu()
    assert c.neon and not c.sve and c.sve_vector_bytes is None and c.source=="cpuinfo"

def test_non_arm_is_conservative(monkeypatch):
    import models.cpu_scan as m
    monkeypatch.setattr(m.platform,"machine",lambda:"x86_64")
    c=m.detect_cpu()
    assert not any((c.neon,c.sve,c.sve2,c.dotprod,c.i8mm,c.bf16))

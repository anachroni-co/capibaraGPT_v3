import ctypes
import pytest
import models.cpu_scan as m

class Call:
    def __init__(self,fn): self.fn=fn
    def __call__(self,*args): return self.fn(*args)

@pytest.mark.parametrize("hw,hw2,expected",[
    (0,0,set()),(2,0,{"asimd"}),(1<<20,0,{"asimddp"}),
    (1<<22,0,{"sve"}),(0,2,{"sve2"}),(0,1<<13,{"i8mm"}),
    (0,1<<14,{"bf16"}),(1<<3,1<<3,set())])
def test_auxv_bits(monkeypatch,hw,hw2,expected):
    from types import SimpleNamespace
    monkeypatch.setattr(ctypes,"CDLL",lambda *a,**k:SimpleNamespace(getauxval=Call(lambda key:{16:hw,26:hw2}[key])))
    assert m._linux_arm_features()==expected

@pytest.mark.parametrize("result,expected",[(0x10020,32),(64,64),(-1,None)])
def test_vector_length(monkeypatch,result,expected):
    from types import SimpleNamespace
    def prctl(*args):
        assert args==(51,0,0,0,0)
        return result
    monkeypatch.setattr(ctypes,"CDLL",lambda *a,**k:SimpleNamespace(prctl=Call(prctl)))
    assert m._sve_length()==expected

@pytest.mark.parametrize("arch,system,features,expected",[
    ("aarch64","Linux",{"sve2"},(False,False,False,False,False,False)),
    ("arm64","Linux",{"asimd","sve","sve2","asimddp","i8mm","bf16"},(True,True,True,True,True,True)),
    ("x86_64","Linux",{"asimd","sve"},(False,False,False,False,False,False)),
    ("arm64","Darwin",{"asimd","sve"},(False,False,False,False,False,False))])
def test_dispatch(monkeypatch,arch,system,features,expected):
    monkeypatch.setattr(m.platform,"machine",lambda:arch)
    monkeypatch.setattr(m.platform,"system",lambda:system)
    monkeypatch.setattr(m,"_linux_arm_features",lambda:features)
    monkeypatch.setattr(m,"_sve_length",lambda:32)
    c=m.detect_cpu()
    assert (c.neon,c.sve,c.sve2,c.dotprod,c.i8mm,c.bf16)==expected
    assert c.sve_vector_bytes==(32 if expected[1] else None)

def test_fallback_intersection(monkeypatch):
    monkeypatch.setattr(m.platform,"machine",lambda:"arm64")
    monkeypatch.setattr(m.platform,"system",lambda:"Linux")
    def unavailable(): raise OSError()
    monkeypatch.setattr(m,"_linux_arm_features",unavailable)
    monkeypatch.setattr(m.Path,"read_text",lambda self:"Features: asimd sve\nFeatures: asimd\n")
    c=m.detect_cpu()
    assert c.neon and not c.sve and c.source=="cpuinfo"

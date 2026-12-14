import numpy as np
import pytest
from models.quantization_sensitivity import tensor_metrics,choose_precision,language_metrics

def test_precision():
    x=np.linspace(-1,1,128,dtype=np.float32).reshape(2,64)
    path="mamba_0/Dense_0/kernel"
    assert choose_precision(path,x,max_relative_rmse=.2,min_cosine=.9)[0]==4
    assert choose_precision(path,x,max_relative_rmse=.01,min_cosine=.99)[0]==8
    assert choose_precision(path,x,max_relative_rmse=0,min_cosine=1)[0]==32
    assert choose_precision("mamba_0/A_log",x,max_relative_rmse=1,min_cosine=0)[0]==32

def test_zero():
    assert tensor_metrics(np.zeros(3),np.zeros(3)).cosine==1
    assert tensor_metrics(np.zeros(3),np.ones(3)).relative_rmse==float("inf")

def test_language():
    a=np.array([[[3.,0.],[np.nan,np.nan]]])
    b=np.array([[[0.,3.],[np.nan,np.nan]]])
    t=np.array([[0,-100]])
    m=np.array([[True,False]])
    same=language_metrics(a,a,t,m)
    assert same["kl"]==0 and same["delta_nll"]==0
    diff=language_metrics(a,b,t,m)
    assert diff["delta_nll"]==pytest.approx(3)
    assert diff["kl"]>0 and diff["top1_agreement"]==0
    with pytest.raises(ValueError):
        language_metrics(a,b,t,~m)

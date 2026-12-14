import itertools
import pytest
from models.cama_policy import select_policy

@pytest.mark.parametrize("prefer_context",[False,True])
@pytest.mark.parametrize("sliding",[False,True])
def test_policy_against_exhaustive_oracle(prefer_context,sliding):
    cost=lambda n,b: 11+n*{0:16,8:6,4:4}[b]
    for budget,target,minimum in itertools.product(range(0,100),range(1,8),range(1,4)):
        if minimum>target: continue
        options=[(n,b) for b in (0,8,4) for n in range(minimum,target+1)
                 if cost(n,b)<=budget and (sliding or n==target)]
        if not options:
            with pytest.raises(ValueError):
                select_policy(cost,budget,target_window=target,min_window=minimum,
                              allow_sliding=sliding,prefer_context=prefer_context)
            continue
        rank=lambda p: (p[0],- (0,8,4).index(p[1])) if prefer_context else (-(0,8,4).index(p[1]),p[0])
        n,b=max(options,key=rank)
        actual=select_policy(cost,budget,target_window=target,min_window=minimum,
                             allow_sliding=sliding,prefer_context=prefer_context)
        assert (actual.capacity,actual.bits,actual.sliding,actual.bytes)==(n,b,sliding,cost(n,b))

@pytest.mark.parametrize("kwargs",[dict(min_window=0),dict(min_window=4),dict(allowed_bits=()),dict(allowed_bits=(3,))])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        select_policy(lambda n,b:n,10,target_window=3,**kwargs)

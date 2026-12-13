import math
import itertools
from types import SimpleNamespace
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from training.lmtp_flax_trainer import compute_lmtp_loss, _cross_entropy, train_lmtp, LMTPTrainConfig

def test_loss_offsets_and_gradient():
    logits=jnp.array([[[0.,1.,2.],[2.,0.,1.],[1.,2.,0.]]])
    ids=jnp.array([[0,1,2,0,1,2,0]])
    mask=jnp.array([[1.,0.,1.]])
    def oracle(offset):
        return sum(math.log(sum(math.exp(float(v)) for v in logits[0,t]))-float(logits[0,t,ids[0,t+offset]]) for t in (0,2))/2
    loss,metrics=compute_lmtp_loss(logits,[logits,logits],ids,mask,2,.3)
    np.testing.assert_allclose(loss,oracle(1)+.3*(oracle(2)+oracle(4)),rtol=1e-6)
    np.testing.assert_allclose(metrics["per_head"],[oracle(2),oracle(4)],rtol=1e-6)
    grad=jax.grad(lambda x:_cross_entropy(x,ids[:,1:4],mask))(logits)
    expected=np.array(jax.nn.softmax(logits))
    expected[0,0,1]-=1
    expected[0,2,0]-=1
    expected[0,1]=0
    np.testing.assert_allclose(grad,expected/2,atol=1e-7)
    assert float(_cross_entropy(logits,ids[:,1:4],jnp.zeros_like(mask)))==0
    with pytest.raises(ValueError):
        compute_lmtp_loss(logits,[logits,logits],ids[:,:-1],mask,2)

class Toy:
    cfg=SimpleNamespace(leap_k=2)
    def apply(self,p,ids,**kwargs):
        b=p["backbone"]["w"]
        h=p["heads"]["w"]
        shape=ids.shape+(3,)
        return jnp.broadcast_to(b,shape),[jnp.broadcast_to(b+h,shape)],None

def test_actual_two_stage_freeze():
    p={"backbone":{"w":jnp.array([1.,2.,3.])},"heads":{"w":jnp.array([.1,.2,.3])}}
    batch=(jnp.array([[0,1,2,0,1]]),jnp.ones((1,3)))
    def run(full):
        return train_lmtp(Toy(),itertools.repeat(batch),LMTPTrainConfig(seq_len=3,batch_size=1,warmup_steps=3,full_steps=full,warmup_lr_steps=0,learning_rate=.01,weight_decay=.2),init_params=p).params
    frozen=run(0)
    np.testing.assert_array_equal(frozen["backbone"]["w"],p["backbone"]["w"])
    assert not np.array_equal(frozen["heads"]["w"],p["heads"]["w"])
    assert not np.array_equal(run(3)["backbone"]["w"],p["backbone"]["w"])

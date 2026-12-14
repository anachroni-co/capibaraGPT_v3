import numpy as np
import pytest
tf=pytest.importorskip("tensorflow")
jax=pytest.importorskip("jax")
pytest.importorskip("flax")
import jax.numpy as jnp
from models.lmtp_flax import SlimFlaxModel
from models.litert_backbone import export_backbone,BackboneRuntime

@pytest.mark.parametrize("tie",[True,False])
@pytest.mark.parametrize("rank",[None,5])
def test_backbone_export(tmp_path,tie,rank):
    model=SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=4,intermediate_size=24,
        vocab_size=32,max_seq_len=8,ssm_layers=(0,),mamba_d_state=3,
        num_kv_heads=2 if rank is None else None,mla_rank=rank,tie_embeddings=tie)
    ids=jnp.array([[1,2,3,4]],dtype=jnp.int32)
    variables=model.init(jax.random.PRNGKey(1),ids)
    expected=model.apply(variables,ids)
    root=export_backbone(tmp_path/"bundle",model,variables["params"],capacity=4)
    runtime=BackboneRuntime(root)
    got=np.stack([runtime.step(np.asarray(ids[:,i])) for i in range(4)],axis=1)
    np.testing.assert_allclose(got,np.asarray(expected),atol=1e-4,rtol=1e-4)
    with pytest.raises(ValueError):
        runtime.step([1])
    runtime.reset()
    with pytest.raises(ValueError):
        runtime.step([32])
    assert runtime.position==0
    np.testing.assert_allclose(runtime.step([1]),got[:,0],atol=1e-4,rtol=1e-4)

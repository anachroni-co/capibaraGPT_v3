import numpy as np
import pytest
from models.quantized_checkpoint import save_checkpoint,load_checkpoint

@pytest.mark.parametrize("bits",[4,8])
def test_roundtrip(tmp_path,bits):
    x=np.arange(130,dtype=np.float32).reshape(2,65)/130
    a=np.ones((2,3),np.float32)
    params={"mamba_0":{"Dense_0":{"kernel":x},"A_log":a}}
    root=save_checkpoint(tmp_path/"bundle",params,model_config={"hidden_size":2},source_revision="test",default_bits=bits)
    restored,m=load_checkpoint(root)
    assert m["source_revision"]=="test"
    assert m["model_config"]=={"hidden_size":2}
    np.testing.assert_array_equal(restored["mamba_0"]["A_log"],a)
    np.testing.assert_allclose(restored["mamba_0"]["Dense_0"]["kernel"],x,atol=1/(2*(7 if bits==4 else 127))+1e-6)
    with pytest.raises(FileExistsError):
        save_checkpoint(root,params,model_config={},source_revision="test")
    target=root/m["entries"][0]["file"]
    with target.open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError,match="integrity"):
        load_checkpoint(root)

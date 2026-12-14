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


def test_packed_loading_and_precision_policy(tmp_path):
    import numpy as np
    from models.weight_quantization import PackedWeight, dequantize_weight
    from models.quantized_matmul import quantized_matmul
    from models.quantization_sensitivity import choose_precision
    from models.quantized_checkpoint import save_checkpoint, load_checkpoint
    w = np.random.default_rng(42).normal(size=(64,64)).astype(np.float32)
    params = {"mamba_0":{"Dense_0":{"kernel":w},"A_log":w}}
    root = tmp_path / "packed"
    def policy(path, x):
        return choose_precision(path,x,max_relative_rmse=.2,min_cosine=.98)[0]
    save_checkpoint(root,params,model_config={},source_revision="test",precision_policy=policy)
    packed,_ = load_checkpoint(root,packed=True)
    dense,_ = load_checkpoint(root)
    p = packed["mamba_0"]["Dense_0"]["kernel"]
    assert isinstance(p,PackedWeight)
    assert p.bits == 4
    np.testing.assert_array_equal(dequantize_weight(p),dense["mamba_0"]["Dense_0"]["kernel"])
    np.testing.assert_array_equal(packed["mamba_0"]["A_log"],w)
    x = np.ones((1,64),np.float32)
    np.testing.assert_allclose(quantized_matmul(x,p),x@dequantize_weight(p),atol=2e-5,rtol=2e-5)


def test_precision_policy_cannot_downgrade_embedding(tmp_path):
    import numpy as np
    import pytest
    from models.quantized_checkpoint import save_checkpoint
    with pytest.raises(ValueError,match="minimum precision"):
        save_checkpoint(tmp_path/"bad",{"embed":{"embedding":np.ones((64,64),np.float32)}},
                        model_config={},source_revision="test",precision_policy=lambda p,x:4)


@pytest.mark.parametrize("fault",["hash","version","filename","shape","dtype","scale","nan_scale","duplicate","path","empty"])
def test_reject_invalid_bundle(tmp_path,fault):
    import json,hashlib
    root=save_checkpoint(tmp_path/"bundle",{"mamba_0":{"Dense_0":{"kernel":np.ones((2,8),np.float32)}}},
                         model_config={},source_revision="test",group_size=8)
    manifest=root/"manifest.json"
    m=json.loads(manifest.read_text())
    e=m["entries"][0]
    target=root/e["file"]
    if fault=="hash": e["sha256"]="0"*64
    elif fault=="version": m["version"]=2
    elif fault=="filename": e["file"]="../outside.npz"
    elif fault=="shape": e["shape"][0]=0
    elif fault=="duplicate":
        import shutil
        shutil.copy(target,root/"00000001.npz")
        m["entries"].append(dict(e,file="00000001.npz"))
    elif fault=="path": e["path"]=["bad/key"]
    elif fault=="empty": m["entries"]=[]
    else:
        with np.load(target,allow_pickle=False) as data:
            c,s=data["codes"],data["scales"]
        if fault=="dtype": c=c.astype(np.int16)
        elif fault=="scale": s.fill(0)
        elif fault=="nan_scale": s.fill(np.nan)
        np.savez(target,codes=c,scales=s)
        e["sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        load_checkpoint(root,packed=True)


def test_digest_without_hashlib_file_digest(tmp_path,monkeypatch):
    # hashlib.file_digest only exists on Python >= 3.11; pyproject supports >= 3.9.
    import hashlib
    from models import litert_deployment, quantized_checkpoint
    monkeypatch.delattr(hashlib,"file_digest",raising=False)
    data=b"capibara"*300_000
    path=tmp_path/"blob"
    path.write_bytes(data)
    expected=hashlib.sha256(data).hexdigest()
    assert quantized_checkpoint._digest(path)==expected
    assert litert_deployment.digest(path)==expected
    params={"mamba_0":{"Dense_0":{"kernel":np.ones((2,64),np.float32)}}}
    root=save_checkpoint(tmp_path/"bundle",params,model_config={},source_revision="test")
    load_checkpoint(root)

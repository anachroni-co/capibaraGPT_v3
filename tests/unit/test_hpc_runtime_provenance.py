import io
import json
import subprocess
from dataclasses import replace
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.runtime_provenance import collect_runtime, digest, emit_runtime, source_identity


def repo(tmp_path):
    subprocess.run(["git","init","-q",str(tmp_path)],check=True)
    (tmp_path/"code.py").write_text("print(1)")
    subprocess.run(["git","-C",str(tmp_path),"add","code.py"],check=True)
    subprocess.run(["git","-C",str(tmp_path),"-c","user.name=CI","-c","user.email=ci@example.invalid","commit","-qm","initial"],check=True)
    return tmp_path


def capture(path,cfg):
    return collect_runtime(repo=path,cfg=cfg,dataset_sha256="a"*64,
        model_config="small",process_count=1,local_devices=2,global_devices=2,
        device_kinds=["cpu","cpu"])


def test_source_clean_dirty_and_missing(tmp_path):
    p=repo(tmp_path/"repo")
    clean=source_identity(p)
    assert len(clean["sha"])==40 and clean["worktree_clean"]
    (p/"code.py").write_text("print(2)")
    assert source_identity(p)=={"sha":clean["sha"],"worktree_clean":False}
    assert source_identity(tmp_path)["sha"] is None


def test_provenance_excludes_private_paths(tmp_path):
    p=repo(tmp_path/"repo")
    cfg=ExperimentConfig("/private/dataset","/private/output",platform="cpu",devices_per_node=2)
    a=capture(p,cfg)
    b=capture(p,replace(cfg,dataset_dir="/other/dataset",checkpoint_dir="/other/output"))
    assert a==b
    assert a["tokenizer_sha256"] is None
    assert a["runtime_sha256"]==digest(a["runtime"])
    stream=io.StringIO()
    emit_runtime(a,stream)
    record=json.loads(stream.getvalue())
    assert record["sha256"]==digest(a)
    assert "/private/" not in stream.getvalue()


def test_runtime_and_configuration_changes_affect_digest(tmp_path):
    p=repo(tmp_path/"repo")
    cfg=ExperimentConfig("/data","/output")
    assert digest(capture(p,cfg))!=digest(capture(p,replace(cfg,seed=43)))

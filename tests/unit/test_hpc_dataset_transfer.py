import hashlib
import json
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pytest
from services.training.artifact_catalog import ArtifactCatalog
from services.training.cpu_shards import file_digest
from services.training.dataset_transfer import DatasetTransfer


class FakeTransport:
    def __init__(self):
        self.files={}
        self.uploads=0
    def run(self,args):
        if args[0]=="find":
            return "\n".join(Path(p).name for p in self.files)
        if "sha256sum" in args[2]:
            p=args[-1]
            return hashlib.sha256(self.files[p]).hexdigest()+"  "+p if p in self.files else "missing"
        return ""
    def upload_file_new(self,path,source):
        assert path not in self.files
        self.files[path]=Path(source).read_bytes()
        self.uploads+=1


def setup(tmp_path):
    root=tmp_path/"dataset"
    root.mkdir()
    p=root/"shard_00000.npy"
    np.save(p,np.array([2,4,3],dtype=np.int32))
    manifest=root/"dataset-manifest.json"
    manifest.write_text(json.dumps({"schema_version":"1.0","vocab_size":32,"total_tokens":3,
        "shards":[{"name":p.name,"sha256":file_digest(p),"size_bytes":p.stat().st_size,"tokens":3}]}))
    digest=file_digest(manifest)
    c=ArtifactCatalog(tmp_path/"db")
    c.register(digest,manifest.stat().st_size,"local",str(manifest))
    t=FakeTransport()
    return digest,c,t,DatasetTransfer(c,t,"/gpfs/data")


def test_stage_and_reuse(tmp_path):
    d,c,t,m=setup(tmp_path)
    assert m.stage(d)["uploaded_files"]==2
    assert m.stage(d)["uploaded_files"]==0
    assert c.lookup(d)["owner"]=="local"
    assert Path(c.lookup(d)["locator"]).exists()


def test_remote_conflict_no_overwrite(tmp_path):
    d,c,t,m=setup(tmp_path)
    t.files[f"/gpfs/data/{d}/shard_00000.npy"]=b"corrupt"
    with pytest.raises(ValueError,match="conflict"):
        m.stage(d)
    assert t.uploads==0 and c.lookup(d)["owner"]=="local"


def test_extra_file_blocks_verification(tmp_path):
    d,c,t,m=setup(tmp_path)
    t.files[f"/gpfs/data/{d}/extra.npy"]=b"unexpected"
    with pytest.raises(ValueError,match="inventory"):
        m.stage(d)
    assert c.lookup(d)["owner"]=="local"

def test_verify_only_never_uploads(tmp_path):
    d,c,t,m=setup(tmp_path)
    with pytest.raises(ValueError,match="missing during handoff"):
        m.stage(d,verify_only=True)
    assert t.uploads==0
    m.stage(d)
    assert m.stage(d,verify_only=True)["uploaded_files"]==0

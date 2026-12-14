import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from services.training.artifact_catalog import ArtifactCatalog
from services.training.dataset_transfer import DatasetTransfer
from services.training.dataset_lifecycle import DatasetLifecycle
from services.training.dataset_cleanup import DatasetCleanup
from services.training.cpu_shards import file_digest


class Transport:
    def __init__(self):
        self.files={}
    def run(self,args):
        if args[0]=="find":
            return "\n".join(Path(p).name for p in self.files)
        if "sha256sum" in args[2]:
            p=args[-1]
            return hashlib.sha256(self.files[p]).hexdigest()+"  "+p if p in self.files else "missing"
        return ""
    def upload_file_new(self,path,source):
        self.files[path]=Path(source).read_bytes()


def setup(tmp_path):
    root=tmp_path/"derived"
    bundle=root/("b"*64)
    bundle.mkdir(parents=True)
    p=bundle/"shard_00000.npy"
    np.save(p,np.array([2,4,3],dtype=np.int32))
    manifest=bundle/"dataset-manifest.json"
    manifest.write_text(json.dumps({"schema_version":"1.0","vocab_size":32,"total_tokens":3,
        "shards":[{"name":p.name,"sha256":file_digest(p),"size_bytes":p.stat().st_size,"tokens":3}]}))
    d=file_digest(manifest)
    c=ArtifactCatalog(tmp_path/"db")
    c.register(d,manifest.stat().st_size,"local",str(manifest))
    t=Transport()
    l=DatasetLifecycle(c,DatasetTransfer(c,t,"/gpfs/data"))
    l.stage(d)
    l.handoff(d)
    return d,c,t,l,DatasetCleanup(l,root),p,manifest


def test_cleanup_requires_confirmation_and_preserves_manifest(tmp_path):
    d,c,t,l,x,p,m=setup(tmp_path)
    assert x.preview(d)["files"]==1
    with pytest.raises(ValueError):
        x.cleanup(d)
    assert p.exists()
    assert x.cleanup(d,confirmed=True)["removed_files"]==1
    assert not p.exists() and m.exists()
    assert c.lookup(d)["owner"]=="gpfs"
    assert l.get(d)["state"]=="COMPLETED"


def test_corrupt_remote_preserves_local(tmp_path):
    d,c,t,l,x,p,m=setup(tmp_path)
    t.files[f"/gpfs/data/{d}/{p.name}"]=b"corrupt"
    with pytest.raises(ValueError):
        x.cleanup(d,confirmed=True)
    assert p.exists() and l.get(d)["state"]=="LOCAL_CLEANUP_PENDING"


def test_resume_after_partial_cleanup(tmp_path):
    d,c,t,l,x,p,m=setup(tmp_path)
    p.unlink()
    assert x.cleanup(d,confirmed=True)["removed_files"]==0
    assert l.get(d)["state"]=="COMPLETED"


def test_independent_owner_blocks_cleanup(tmp_path):
    d,c,t,l,x,p,m=setup(tmp_path)
    c.register(file_digest(p),p.stat().st_size,"local",str(p))
    with pytest.raises(ValueError,match="independent"):
        x.cleanup(d,confirmed=True)
    assert p.exists()


def test_unexpected_file_blocks_cleanup(tmp_path):
    d,c,t,l,x,p,m=setup(tmp_path)
    (p.parent/"original.txt").write_text("keep")
    with pytest.raises(ValueError,match="Unexpected"):
        x.cleanup(d,confirmed=True)
    assert p.exists()

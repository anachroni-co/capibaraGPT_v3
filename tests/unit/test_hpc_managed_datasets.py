import json
import hashlib
import sqlite3
import numpy as np
import pytest
from unittest.mock import Mock
from services.training.artifact_catalog import ArtifactCatalog
from services.training.dataset_lifecycle import DatasetLifecycle
from services.training.managed_datasets import ManagedDatasets
from training.hpc.distributed_dataset import DistributedTokenDataset


def test_catalog_requires_handoff(tmp_path):
    c=ArtifactCatalog(tmp_path/"db")
    t=Mock()
    t.catalog=c
    t.root="/gpfs/data"
    d="a"*64
    dest=f"{t.root}/{d}/dataset-manifest.json"
    c.register(d,1,"local",str(tmp_path/"manifest"))
    l=DatasetLifecycle(c,t)
    m=ManagedDatasets(c,t.root)
    assert m.ids()==[]
    with pytest.raises(ValueError):
        m.resolve(d)
    t.stage.return_value={"verified":True,"manifest_sha256":d,"remote_manifest":dest}
    l.stage(d)
    assert m.ids()==[]
    l.handoff(d)
    assert m.ids()==[d]
    assert m.resolve(d)==f"{t.root}/{d}"
    assert ManagedDatasets(c,"/other").ids()==[]


def make_bundle(root):
    p=root/"shard_00000.npy"
    np.save(p,np.arange(33,dtype=np.int32)%20)
    doc={"schema_version":"1.0","vocab_size":32,"model_vocab_size":32,"tokenizer_sha256":"b"*64,
         "total_tokens":33,"shards":[{"name":p.name,"tokens":33,"size_bytes":p.stat().st_size,
         "sha256":hashlib.sha256(p.read_bytes()).hexdigest()}]}
    payload=json.dumps(doc).encode()
    (root/"dataset-manifest.json").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest(),p


def test_pinned_manifest_and_shards(tmp_path):
    d,p=make_bundle(tmp_path)
    dataset=DistributedTokenDataset(tmp_path,4,1,1,0,32,d)
    assert dataset.tokenizer_sha256=="b"*64
    assert dataset.batch(0)[0].shape==(1,4)
    with pytest.raises(ValueError,match="manifest digest"):
        DistributedTokenDataset(tmp_path,4,1,1,0,32,"c"*64)
    np.save(p,np.zeros(33,dtype=np.int32))
    with pytest.raises(ValueError,match="shard integrity"):
        DistributedTokenDataset(tmp_path,4,1,1,0,32,d)


def test_extra_shard_rejected(tmp_path):
    d,p=make_bundle(tmp_path)
    np.save(tmp_path/"extra.npy",np.arange(12))
    with pytest.raises(ValueError,match="inventory"):
        DistributedTokenDataset(tmp_path,4,1,1,0,32,d)

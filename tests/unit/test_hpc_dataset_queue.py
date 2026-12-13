from unittest.mock import Mock
import pytest
from services.training.artifact_catalog import ArtifactCatalog
from services.training.dataset_lifecycle import DatasetLifecycle
from services.training.dataset_queue import DatasetQueue


def setup(tmp_path):
    c=ArtifactCatalog(tmp_path/"db")
    d="a"*64
    c.register(d,1,"local",str(tmp_path/"dataset-manifest.json"))
    t=Mock()
    t.catalog=c
    t.root="/gpfs/data"
    t.stage.return_value={"verified":True,"manifest_sha256":d,"remote_manifest":f"{t.root}/{d}/dataset-manifest.json"}
    l=DatasetLifecycle(c,t)
    return d,c,t,DatasetQueue(l)


def test_queue_and_explicit_worker(tmp_path):
    d,c,t,q=setup(tmp_path)
    ident=q.enqueue(d,"stage")
    t.stage.assert_not_called()
    with pytest.raises(ValueError):
        q.enqueue(d,"stage")
    assert q.run_one()==ident
    assert q.list()[0]["state"]=="COMPLETED"
    q.enqueue(d,"handoff")
    q.run_one()
    assert c.lookup(d)["owner"]=="gpfs"
    assert q.run_one() is None


def test_uncertain_blocks_worker(tmp_path):
    d,c,t,q=setup(tmp_path)
    q.enqueue(d,"stage")
    t.stage.side_effect=RuntimeError("network")
    with pytest.raises(RuntimeError):
        q.run_one()
    assert q.list()[0]["state"]=="UNCERTAIN"
    with pytest.raises(ValueError):
        q.run_one()
    assert c.lookup(d)["owner"]=="local"


def test_unverified_handoff_rejected(tmp_path):
    d,c,t,q=setup(tmp_path)
    with pytest.raises(ValueError):
        q.enqueue(d,"handoff")
    assert q.list()==[]

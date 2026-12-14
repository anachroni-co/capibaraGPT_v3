from unittest.mock import Mock
import pytest
from services.training.artifact_catalog import ArtifactCatalog
from services.training.dataset_lifecycle import DatasetLifecycle


def setup(tmp_path):
    c=ArtifactCatalog(tmp_path/"db")
    digest="a"*64
    source=tmp_path/"manifest.json"
    source.write_text("{}")
    c.register(digest,2,"local",str(source))
    t=Mock()
    t.catalog=c
    t.root="/gpfs/data"
    t.stage.return_value={"verified":True,"manifest_sha256":digest,"remote_manifest":f"{t.root}/{digest}/dataset-manifest.json"}
    return c,t,DatasetLifecycle(c,t),digest,source


def test_handoff_atomic_and_retains_source(tmp_path):
    c,t,l,d,p=setup(tmp_path)
    assert l.stage(d)["state"]=="REMOTE_VERIFIED"
    assert c.lookup(d)["owner"]=="local"
    assert l.handoff(d)["state"]=="LOCAL_CLEANUP_PENDING"
    t.stage.assert_called_with(d,verify_only=True)
    assert c.lookup(d)["owner"]=="gpfs"
    assert p.exists()
    with pytest.raises(ValueError):
        l.handoff(d)


def test_failed_reverification_retains_owner(tmp_path):
    c,t,l,d,p=setup(tmp_path)
    l.stage(d)
    t.stage.side_effect=ValueError("remote missing")
    with pytest.raises(ValueError):
        l.handoff(d)
    assert c.lookup(d)["owner"]=="local"
    assert l.get(d)["state"]=="REMOTE_VERIFIED"
    assert p.exists()


def test_interrupted_transfer_requires_explicit_reconciliation(tmp_path):
    c,t,l,d,p=setup(tmp_path)
    t.stage.side_effect=RuntimeError("network")
    with pytest.raises(RuntimeError):
        l.stage(d)
    assert l.get(d)["state"]=="TRANSFERRING"
    with pytest.raises(ValueError):
        l.stage(d)
    with pytest.raises(ValueError):
        l.reconcile(d)
    t.stage.side_effect=None
    assert l.reconcile(d,controller_stopped=True)["state"]=="REMOTE_VERIFIED"


def test_invalid_receipt_never_transfers_owner(tmp_path):
    c,t,l,d,p=setup(tmp_path)
    l.stage(d)
    t.stage.return_value["verified"]=False
    with pytest.raises(ValueError):
        l.handoff(d)
    assert c.lookup(d)["owner"]=="local"


def test_catalog_projection(tmp_path):
    c,t,l,d,p=setup(tmp_path)
    assert l.list()==[]
    c.register("b"*64,1,"local",str(tmp_path/"dataset-manifest.json"))
    assert l.list()==[{"digest":"b"*64,"owner":"local","state":"LOCAL"}]

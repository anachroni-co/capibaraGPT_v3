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


def test_committed_receipt_recovery(tmp_path):
    import sqlite3
    d,c,t,q=setup(tmp_path)
    ident=q.enqueue(d,"stage")
    q.run_one()
    with sqlite3.connect(c.path) as db:
        db.execute("UPDATE dataset_tasks SET state='RUNNING' WHERE id=?",(ident,))
    t.stage.reset_mock()
    assert q.reconcile_committed(ident)==ident
    t.stage.assert_not_called()
    assert q.list()[0]["state"]=="COMPLETED"


def test_resume_requires_acknowledgement(tmp_path):
    d,c,t,q=setup(tmp_path)
    ident=q.enqueue(d,"stage")
    t.stage.side_effect=RuntimeError("network")
    with pytest.raises(RuntimeError):
        q.run_one()
    with pytest.raises(ValueError):
        q.reconcile_committed(ident)
    with pytest.raises(ValueError):
        q.resume_interrupted(ident)
    t.stage.side_effect=None
    assert q.resume_interrupted(ident,remote_stopped=True)==ident
    assert q.list()[0]["state"]=="COMPLETED"


def test_worker_lock_prevents_concurrent_claim(tmp_path):
    from services.training.worker_lock import worker_lock
    d,c,t,q=setup(tmp_path)
    q.enqueue(d,"stage")
    with worker_lock(c.path):
        with pytest.raises(ValueError,match="already active"):
            q.run_one()
    t.stage.assert_not_called()
    assert q.run_one() is not None


def test_recovery_rejects_mismatched_receipt(tmp_path):
    import sqlite3
    d,c,t,q=setup(tmp_path)
    ident=q.enqueue(d,"stage")
    q.run_one()
    with sqlite3.connect(c.path) as db:
        db.execute("UPDATE dataset_tasks SET state='UNCERTAIN' WHERE id=?",(ident,))
        db.execute("UPDATE dataset_handoffs SET state='TRANSFERRING' WHERE digest=?",(d,))
    with pytest.raises(ValueError,match="matching committed"):
        q.reconcile_committed(ident)
    assert q.list()[0]["state"]=="UNCERTAIN"


def test_resume_authorization_consumed_once(tmp_path):
    from services.training.connectivity import Connectivity
    d,c,t,q=setup(tmp_path)
    ident=q.enqueue(d,"stage")
    t.stage.side_effect=RuntimeError("network")
    with pytest.raises(RuntimeError):
        q.run_one()
    with pytest.raises(ValueError):
        q.request_resume(ident)
    q.request_resume(ident,remote_stopped=True)
    policy=Connectivity(c.path)
    with pytest.raises(RuntimeError):
        q.dispatch_resume(policy)
    policy.set(True)
    with pytest.raises(RuntimeError):
        q.dispatch_resume(policy)
    assert q.dispatch_resume(policy) is None
    t.stage.side_effect=None
    q.request_resume(ident,remote_stopped=True)
    assert q.dispatch_resume(policy)==ident
    assert q.list()[0]["state"]=="COMPLETED"

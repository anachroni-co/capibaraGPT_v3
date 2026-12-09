from concurrent.futures import ThreadPoolExecutor
import sqlite3
import pytest
from services.training.experiment_service import ExperimentStore
from training.hpc.experiment_registry import ExperimentRegistry
from services.training.migrate_database import migrate
from services.training.local_database import open_local_database
from services.training.sync_outbox import SyncOutbox
from services.training.registry_export import export_manifest
from services.training.schemas import ExperimentRequest


def legacy(tmp_path):
    e,s = tmp_path/"exp.db",tmp_path/"sub.db"
    store,registry = ExperimentStore(e),ExperimentRegistry(s)
    exp = store.create(ExperimentRequest(dataset_id="corpus").model_dump())
    store.claim(exp["id"])
    registry.reserve(exp["id"],120,240)
    registry.record(exp["id"],"42")
    store.submitted(exp["id"],"42")
    return e,s,exp["id"]


def test_migration_preserves_receipts_and_budget(tmp_path):
    e,s,ident = legacy(tmp_path)
    dest = migrate(e,s,tmp_path/"studio.db")
    store,registry,_,_ = open_local_database(dest)
    assert store.get(ident)["job_id"] == registry.confirmed_job(ident) == "42"
    with pytest.raises(ValueError):
        registry.reserve("other",121,240)
    assert ExperimentStore(e).get(ident)["job_id"] == "42"
    with pytest.raises(FileExistsError):
        migrate(e,s,dest)


def test_migration_conflict_preserves_originals(tmp_path):
    e,s,ident = legacy(tmp_path)
    with sqlite3.connect(s) as db:
        db.execute("UPDATE submissions SET job_id='43'")
    with pytest.raises(ValueError):
        migrate(e,s,tmp_path/"studio.db")
    assert not (tmp_path/"studio.db").exists()
    assert ExperimentRegistry(s).confirmed_job(ident) == "43"


def test_outbox_dedup_and_reopen(tmp_path):
    e,s,ident = legacy(tmp_path)
    store = ExperimentStore(e)
    envelope = export_manifest(store.get(ident),store.attempts(ident),"marenostrum5")
    path = tmp_path/"out.db"
    queue = SyncOutbox(path)
    digest = queue.enqueue(envelope)
    assert queue.enqueue(envelope) == digest
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(row is not None for row in pool.map(lambda _:queue.claim_next(),range(4))) == 1
    reopened = SyncOutbox(path)
    assert reopened.claim_next() is None
    assert reopened.status(digest)["state"] == "PUBLISHING"
    with pytest.raises(ValueError):
        reopened.confirm(digest,"a"*40,"b"*64)
    reopened.confirm(digest,"a"*40,digest)
    reopened.confirm(digest,"a"*40,digest)
    assert reopened.status(digest)["state"] == "PUBLISHED"


def test_outbox_reject_tampering(tmp_path):
    e,s,ident = legacy(tmp_path)
    store = ExperimentStore(e)
    envelope = export_manifest(store.get(ident),store.attempts(ident),"marenostrum5")
    envelope["manifest"]["specification"]["seed"] = 123
    with pytest.raises(ValueError):
        SyncOutbox(tmp_path/"out.db").enqueue(envelope)

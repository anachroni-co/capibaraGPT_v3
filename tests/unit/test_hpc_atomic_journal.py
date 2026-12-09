from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
import sqlite3
import pytest
from services.training.local_database import open_local_database
from services.training.atomic_journal import AtomicJournal
from services.training.schemas import ExperimentRequest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.providers.marenostrum5 import MareNostrumProvider, Allocation
from training.hpc.compute_provider import JobRef, JobState, JobStatus


def setup(tmp_path):
    store,registry,_,_ = open_local_database(tmp_path/"studio.db")
    journal = AtomicJournal(store,registry)
    ident = store.create(ExperimentRequest(dataset_id="corpus").model_dump())["id"]
    profile = ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128,240)
    transport = Mock()
    provider = MareNostrumProvider(profile,transport,registry,
        lambda eid:(ExperimentConfig("/tokens",f"/runs/{eid}/checkpoints"),Allocation(1,30)),
        atomic_journal=journal)
    provider.slurm = Mock()
    provider.slurm.submit.return_value = "42"
    return store,registry,journal,ident,provider


def test_budget_failure_rolls_back_attempt(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    registry.reserve("other", 121,240)
    with pytest.raises(ValueError):
        provider.submit(ident)
    assert store.get(ident)["state"] == "DRAFT"
    assert store.attempts(ident) == []
    provider.transport.run.assert_not_called()


def test_atomic_claim_concurrent(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    def claim(_):
        try:
            journal.claim_initial(ident,120,240)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(claim,range(4))) == 1
    assert len(store.attempts(ident)) == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT SUM(gpu_minutes) FROM reservations").fetchone()[0] == 120


def test_receipt_atomic_and_duplicate_blocked(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    assert provider.submit(ident).scheduler_id == "42"
    assert store.get(ident)["job_id"] == registry.confirmed_job(ident) == "42"
    with pytest.raises(ValueError):
        provider.submit(ident)
    provider.slurm.submit.assert_called_once()


def test_lost_receipt_preserves_claim(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    provider.slurm.submit.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        provider.submit(ident)
    assert store.get(ident)["state"] == "SUBMITTING"
    assert registry.confirmed_job(ident) is None
    with pytest.raises(ValueError):
        provider.submit(ident)
    provider.slurm.submit.assert_called_once()


def test_atomic_recovery(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    provider.submit(ident)
    store.observe(ident,"42","TIMEOUT")
    provider.slurm.recovery_parent.return_value = JobStatus(JobRef("marenostrum5","42"),JobState.TIMEOUT,"TIMEOUT","0:0")
    provider.transport.run.return_value = "ready"
    provider.slurm.submit.return_value = "43"
    assert provider.submit_recovery(ident,20).scheduler_id == "43"
    assert store.attempts(ident)[1]["job_id"] == registry.confirmed_recovery(ident,2) == "43"
    assert store.get(ident)["job_id"] == "42"


def test_failed_receipt_transaction_rolls_back(tmp_path):
    store,registry,journal,ident,provider = setup(tmp_path)
    journal.claim_initial(ident,120,240)
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE attempts SET state='UNKNOWN' WHERE experiment_id=?", (ident,))
    with pytest.raises(ValueError):
        journal.confirm_initial(ident,"42")
    assert registry.confirmed_job(ident) is None
    assert store.get(ident)["job_id"] is None

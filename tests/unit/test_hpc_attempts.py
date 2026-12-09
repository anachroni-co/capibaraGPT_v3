import sqlite3
from concurrent.futures import ThreadPoolExecutor
import pytest
from services.training.experiment_service import ExperimentStore


def test_migration_preserves_existing_jobs(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE experiments (id TEXT PRIMARY KEY, specification TEXT NOT NULL, state TEXT NOT NULL, job_id TEXT UNIQUE)")
        db.execute("INSERT INTO experiments VALUES ('old','{}','SUBMITTED','42')")
    store = ExperimentStore(path)
    assert store.attempts("old")[0]["job_id"] == "42"
    assert len(ExperimentStore(path).attempts("old")) == 1


def test_unknown_and_active_attempts_block_retry(tmp_path):
    store = ExperimentStore(tmp_path / "db")
    ident = store.create({"dataset_id": "corpus"})["id"]
    assert store.claim(ident)
    assert not store.claim(ident)
    with pytest.raises(ValueError):
        store.prepare_retry(ident, 1, 20)
    store.submitted(ident, "42")
    for state in ("RUNNING", "UNKNOWN"):
        store.observe(ident, "42", state)
        with pytest.raises(ValueError):
            store.prepare_retry(ident, 1, 20)


def test_interrupted_attempt_has_single_successor(tmp_path):
    store = ExperimentStore(tmp_path / "db")
    ident = store.create({"dataset_id": "corpus"})["id"]
    store.claim(ident)
    store.submitted(ident, "42")
    store.observe(ident, "42", "TIMEOUT")
    store.observe(ident, "42", "RUNNING")
    def prepare(_):
        try:
            return store.prepare_retry(ident, 1, 20)
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(prepare, range(4))).count(2) == 1
    old, new = store.attempts(ident)
    assert old["state"] == "TIMEOUT"
    assert new["state"] == "PREPARED"
    assert new["parent_number"] == 1
    assert new["checkpoint_step"] == 20
    assert new["job_id"] is None
    assert new["specification"] == old["specification"]


def test_completed_attempt_cannot_resume(tmp_path):
    store = ExperimentStore(tmp_path / "db")
    ident = store.create({})["id"]
    store.claim(ident)
    store.submitted(ident, "42")
    store.observe(ident, "42", "COMPLETED")
    with pytest.raises(ValueError):
        store.prepare_retry(ident, 1, 20)

from unittest.mock import Mock
import sqlite3
from services.training.local_dispatcher import dispatch,pending


def setup(tmp_path):
    p=tmp_path/"db"
    with sqlite3.connect(p) as db:
        for table in ("cpu_tasks","dataset_tasks"):
            db.execute(f"CREATE TABLE {table}(state TEXT)")
    return p


def test_idle_does_not_run_workers(tmp_path):
    p=setup(tmp_path)
    worker=Mock()
    assert dispatch({"cpu_tasks":worker},p)=={"state":"IDLE"}
    worker.run_one.assert_not_called()


def test_explicit_queue_and_transfer_priority(tmp_path):
    p=setup(tmp_path)
    with sqlite3.connect(p) as db:
        db.execute("INSERT INTO cpu_tasks VALUES ('QUEUED')")
        db.execute("INSERT INTO dataset_tasks VALUES ('QUEUED')")
    a,b=Mock(),Mock()
    b.run_one.return_value=7
    assert dispatch({"cpu_tasks":a,"dataset_tasks":b},p)["task_id"]==7
    a.run_one.assert_not_called()


def test_uncertain_cross_queue_blocks(tmp_path):
    p=setup(tmp_path)
    with sqlite3.connect(p) as db:
        db.execute("INSERT INTO cpu_tasks VALUES ('UNCERTAIN')")
        db.execute("INSERT INTO dataset_tasks VALUES ('QUEUED')")
    worker=Mock()
    assert dispatch({"dataset_tasks":worker},p)["state"]=="BLOCKED"
    worker.run_one.assert_not_called()


def test_runtime_uncertainty_blocks_other_queues(tmp_path):
    p=setup(tmp_path)
    with sqlite3.connect(p) as db:
        db.execute("CREATE TABLE runtime_tasks(state TEXT)")
        db.execute("INSERT INTO runtime_tasks VALUES ('UNCERTAIN')")
        db.execute("INSERT INTO cpu_tasks VALUES ('QUEUED')")
    worker=Mock()
    assert dispatch({"cpu_tasks":worker},p)=={"state":"BLOCKED","queue":"runtime_tasks"}
    worker.run_one.assert_not_called()

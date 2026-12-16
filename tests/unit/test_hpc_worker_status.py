import sqlite3
from services.training.worker_status import worker_status


def test_empty_database(tmp_path):
    result=worker_status(tmp_path/"db")
    assert result["dispatch_blocked"] is False
    assert result["process_liveness"]=="not_observed"


def test_unresolved_cross_queue(tmp_path):
    p=tmp_path/"db"
    with sqlite3.connect(p) as db:
        db.execute("CREATE TABLE cpu_tasks(id INTEGER,state TEXT)")
        db.execute("CREATE TABLE dataset_tasks(id INTEGER,state TEXT)")
        db.executemany("INSERT INTO cpu_tasks VALUES (?,?)",[(1,"QUEUED"),(2,"UNCERTAIN")])
        db.execute("INSERT INTO dataset_tasks VALUES (3,'RUNNING')")
    result=worker_status(p)
    assert result["dispatch_blocked"] is True
    assert result["queues"]["cpu"]["unresolved"]==[{"id":2,"state":"UNCERTAIN"}]
    assert result["queues"]["dataset"]["counts"]["RUNNING"]==1


def test_runtime_task_uncertainty_visible(tmp_path):
    p=tmp_path/"db"
    with sqlite3.connect(p) as db:
        db.execute("CREATE TABLE runtime_tasks(id INTEGER,state TEXT)")
        db.execute("INSERT INTO runtime_tasks VALUES (5,'UNCERTAIN')")
    result=worker_status(p)
    assert result["dispatch_blocked"]
    assert result["queues"]["runtime"]["unresolved"]==[{"id":5,"state":"UNCERTAIN"}]

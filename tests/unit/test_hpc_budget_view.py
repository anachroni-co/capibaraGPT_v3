from types import SimpleNamespace
import sqlite3
import pytest
from training.hpc.experiment_registry import ExperimentRegistry
from services.training.budget_view import BudgetView


def setup(tmp_path):
    registry=ExperimentRegistry(tmp_path/"db")
    return registry,BudgetView(registry,SimpleNamespace(total_gpu_minutes=480,max_nodes=2,max_minutes=60))


def test_budget_uses_existing_journal(tmp_path):
    r,v=setup(tmp_path)
    r.reserve("a",120,480)
    r.record("a","42")
    r.reserve("b",60,480)
    s=v.snapshot()
    assert s["reserved_gpu_minutes"]==180 and s["remaining_gpu_minutes"]==300
    assert s["unconfirmed_gpu_minutes"]==60
    assert s["actual_consumed_gpu_minutes"] is None
    assert s["count"]==2
    assert len(v.snapshot(limit=1,offset=1)["reservations"])==1


def test_recovery_counted_without_double_count(tmp_path):
    r,v=setup(tmp_path)
    r.reserve("a",120,480)
    r.record("a","42")
    with sqlite3.connect(r.path) as db:
        db.execute("INSERT INTO recovery_reservations(experiment_id,attempt,parent_job_id,checkpoint_step,gpu_minutes,configuration) VALUES ('a',2,'42',20,120,'{}')")
    s=v.snapshot()
    assert s["reserved_gpu_minutes"]==240
    assert s["unconfirmed_gpu_minutes"]==120
    assert s["remaining_gpu_minutes"]==240


def test_estimate_not_reservation(tmp_path):
    r,v=setup(tmp_path)
    assert v.estimate(2,60)["fits"]
    r.reserve("a",1,480)
    assert not v.estimate(2,60)["fits"]
    assert v.snapshot()["reserved_gpu_minutes"]==1
    with pytest.raises(ValueError):
        v.estimate(3,30)


def test_legacy_blocks_available_estimate(tmp_path):
    r,v=setup(tmp_path)
    with sqlite3.connect(r.path) as db:
        db.execute("INSERT INTO submissions VALUES ('old','SUBMITTED','42')")
    assert v.snapshot()["remaining_gpu_minutes"] is None
    assert not v.estimate(1,1)["fits"]

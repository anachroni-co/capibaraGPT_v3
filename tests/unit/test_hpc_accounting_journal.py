from types import SimpleNamespace
import pytest
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.compute_provider import JobRef, JobStatus, JobState
from services.training.accounting_journal import AccountingJournal
from services.training.budget_view import BudgetView


def setup(tmp_path):
    r=ExperimentRegistry(tmp_path/"db")
    r.reserve("exp",240,480)
    r.record("exp","42")
    j=AccountingJournal(r.path)
    ref=JobRef("marenostrum5","42")
    status=JobStatus(ref,JobState.TIMEOUT,"TIMEOUT","0:0")
    accounting={"source":"sacct","raw_state":"TIMEOUT","elapsed_seconds":1800,"allocated_gpus":4}
    return r,j,ref,status,accounting


def test_final_accounting_idempotent_no_refund(tmp_path):
    r,j,ref,s,a=setup(tmp_path)
    result=j.record("exp",1,ref,s,a)
    assert result==j.record("exp",1,ref,s,a)
    assert result["allocated_gpu_seconds"]==7200
    assert result["difference_gpu_seconds"]==7200
    assert not result["refund_applied"]
    assert len(j.list("exp"))==1
    assert BudgetView(r,SimpleNamespace(total_gpu_minutes=480,max_nodes=2,max_minutes=60)).snapshot()["remaining_gpu_minutes"]==240


def test_nonterminal_rejected(tmp_path):
    r,j,ref,s,a=setup(tmp_path)
    a["raw_state"]="RUNNING"
    with pytest.raises(ValueError):
        j.record("exp",1,ref,JobStatus(ref,JobState.RUNNING,"RUNNING","0:0"),a)
    assert j.list("exp")==[]


def test_conflicting_accounting_rejected(tmp_path):
    r,j,ref,s,a=setup(tmp_path)
    j.record("exp",1,ref,s,a)
    a["elapsed_seconds"]=1801
    with pytest.raises(ValueError):
        j.record("exp",1,ref,s,a)


def test_wrong_job_and_missing_count(tmp_path):
    r,j,ref,s,a=setup(tmp_path)
    with pytest.raises(ValueError):
        j.record("other",1,ref,s,a)
    a["allocated_gpus"]=None
    with pytest.raises(ValueError):
        j.record("exp",1,ref,s,a)

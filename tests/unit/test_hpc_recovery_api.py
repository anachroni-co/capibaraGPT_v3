from unittest.mock import Mock
from fastapi.testclient import TestClient
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from services.training.api import create_app
from services.training.experiment_service import ExperimentStore


def setup(tmp_path, enabled=True):
    store = ExperimentStore(tmp_path / "db")
    provider = Mock()
    provider.name = "marenostrum5"
    provider.submit.return_value = JobRef(provider.name,"42")
    provider.status.return_value = JobStatus(JobRef(provider.name,"42"),JobState.TIMEOUT,"TIMEOUT")
    provider.submit_recovery.return_value = JobRef(provider.name,"43")
    profile = ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128,480)
    client = TestClient(create_app(token="x"*40,store=store,profile=profile,
        datasets={"corpus":"/tokens"},provider_factory=lambda _:provider,enable_remote_resume=enabled))
    client.headers["Authorization"]="Bearer "+"x"*40
    ident=client.post("/experiments",json={"dataset_id":"corpus"}).json()["id"]
    url="/experiments/"+ident
    assert client.post(url+"/submit").status_code==200
    assert client.get(url+"/status").status_code==200
    return client,provider,url


def test_recovery_switches_active_job(tmp_path):
    c,p,u=setup(tmp_path)
    assert c.post(u+"/recover",json={"checkpoint_step":20}).status_code==200
    assert c.post(u+"/recover",json={"checkpoint_step":20}).status_code==409
    p.submit_recovery.assert_called_once()
    assert c.post(u+"/cancel").json()["job_id"]=="43"
    assert c.get(u).json()["job_id"]=="42"
    assert c.get(u+"/attempts").json()["attempts"][1]["job_id"]=="43"


def test_recovery_default_disabled(tmp_path):
    c,p,u=setup(tmp_path,False)
    assert c.post(u+"/recover",json={"checkpoint_step":20}).status_code==409
    p.submit_recovery.assert_not_called()


def test_uncertain_receipt_reconciliation(tmp_path):
    c,p,u=setup(tmp_path)
    p.submit_recovery.side_effect=TimeoutError()
    assert c.post(u+"/recover",json={"checkpoint_step":20}).status_code==503
    assert c.post(u+"/cancel").status_code==409
    p.reconcile_recovery.return_value=None
    assert c.post(u+"/recover/reconcile").status_code==409
    p.reconcile_recovery.return_value=JobRef(p.name,"43")
    assert c.post(u+"/recover/reconcile").status_code==200
    assert c.post(u+"/recover/reconcile").status_code==200
    p.submit_recovery.assert_called_once()

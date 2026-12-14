from unittest.mock import Mock
from fastapi.testclient import TestClient
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from services.training.api import create_app
from services.training.experiment_service import ExperimentStore


def test_private_api(tmp_path):
    token = "x" * 40
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    provider = Mock()
    provider.name = "marenostrum5"
    provider.submit.return_value = JobRef(provider.name, "42")
    provider.status.return_value = JobStatus(JobRef(provider.name, "42"), JobState.RUNNING, "RUNNING")
    app = create_app(token=token, store=ExperimentStore(tmp_path / "experiments.db"),
        profile=profile, datasets={"corpus": "/private/tokens"}, provider_factory=lambda _: provider)
    client = TestClient(app)
    assert client.get("/clusters").status_code == 401
    client.headers["Authorization"] = "Bearer " + token
    assert client.get("/datasets").json() == [{"id": "corpus"}]
    assert client.post("/experiments", json={"dataset_id": "corpus", "nodes": 3}).status_code == 422
    assert client.post("/experiments", json={"dataset_id": "corpus", "dataset_dir": "/etc"}).status_code == 422
    assert client.post("/experiments", json={"dataset_id": "other"}).status_code == 422
    result = client.post("/experiments", json={"dataset_id": "corpus"})
    assert result.status_code == 201
    url = "/experiments/" + result.json()["id"]
    assert client.post(url + "/submit").status_code == 200
    assert client.post(url + "/submit").status_code == 409
    provider.submit.assert_called_once()
    assert client.get(url + "/status").json()["state"] == "RUNNING"
    assert client.post(url + "/cancel").status_code == 202
    assert client.get("/schema").status_code == 200


def test_desktop_readiness_authenticated(tmp_path,monkeypatch):
    profile=ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128)
    provider=Mock()
    app=create_app(token="x"*40,store=ExperimentStore(tmp_path/"db"),profile=profile,datasets={},provider_factory=lambda _:provider)
    client=TestClient(app)
    monkeypatch.setenv("CAPIBARA_DESKTOP_NONCE","a"*64)
    assert client.get("/desktop/ready").status_code==401
    client.headers["Authorization"]="Bearer "+"x"*40
    assert client.get("/desktop/ready").text=="capibara-api:"+"a"*64
    monkeypatch.delenv("CAPIBARA_DESKTOP_NONCE")
    assert client.get("/desktop/ready").status_code==404


def test_offline_gate_precedes_submission(tmp_path):
    from services.training.connectivity import Connectivity
    profile=ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128)
    store=ExperimentStore(tmp_path/"db")
    policy=Connectivity(store.path)
    provider=Mock()
    app=create_app(token="x"*40,store=store,profile=profile,datasets={},provider_factory=lambda _:provider,connectivity=policy)
    client=TestClient(app)
    assert client.get("/connectivity").status_code==401
    client.headers["Authorization"]="Bearer "+"x"*40
    assert client.get("/connectivity").json()["remote_enabled"] is False
    assert client.post("/experiments/unknown/submit").status_code==409
    provider.submit.assert_not_called()
    assert client.post("/connectivity",json={"remote_enabled":"true"}).status_code==422
    assert client.post("/connectivity",json={"remote_enabled":True}).json()["remote_enabled"] is True
    assert client.post("/connectivity",json={"remote_enabled":False}).json()["remote_enabled"] is False

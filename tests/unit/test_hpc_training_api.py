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


def test_module_details_requires_auth_online_and_safe_name(tmp_path):
    from services.training.connectivity import Connectivity
    from services.training.hpc_profile_view import HPCProfileView
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    transport = Mock(host_alias="mn5")
    transport.run.return_value = '/apps/python/3.11.5-gcc.lua:\nprereq("mkl")\nprereq("hdf5")'
    view = HPCProfileView(profile, transport, {})
    provider = Mock(name="provider")
    provider.name = "marenostrum5"
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: provider, profile_view=view,
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    url = "/hpc/module-details"
    request = {"module": "python/3.11.5-gcc"}
    assert client.post(url, json=request).status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.post(url, json=request).status_code == 409
    transport.run.assert_not_called()
    assert client.post("/connectivity", json={"remote_enabled": True}).status_code == 200
    assert client.post(url, json={"module": "python/3;id"}).status_code == 422
    assert client.post(url, json={**request, "command": "load"}).status_code == 422
    transport.run.assert_not_called()
    result = client.post(url, json=request)
    assert result.status_code == 200
    assert result.json()["prerequisites"] == ["hdf5", "mkl"]
    assert not result.json()["submission_authorized"]
    transport.run.assert_called_once()
    provider.submit.assert_not_called()


def test_module_preview_requires_online_and_valid_selection(tmp_path):
    from services.training.connectivity import Connectivity
    from services.training.hpc_profile_view import HPCProfileView
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    transport = Mock(host_alias="mn5")
    transport.run.return_value = "__CAPIBARA_MODULE_DETAIL__ cuda/12.6\n/apps/cuda/12.6.lua:\n"
    provider = Mock()
    provider.name = "marenostrum5"
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: provider, profile_view=HPCProfileView(profile, transport, {}),
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    url = "/hpc/module-preview"
    assert client.post(url, json={"modules": ["cuda/12.6"]}).status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.post(url, json={"modules": ["cuda/12.6"]}).status_code == 409
    transport.run.assert_not_called()
    client.post("/connectivity", json={"remote_enabled": True})
    assert client.post(url, json={"modules": ["cuda/12.6", "cuda/12.6"]}).status_code == 422
    transport.run.assert_not_called()
    result = client.post(url, json={"modules": ["cuda/12.6"]})
    assert result.status_code == 200 and result.json()["order"] == ["cuda/12.6"]
    assert not result.json()["submission_authorized"]
    transport.run.assert_called_once()
    provider.submit.assert_not_called()


def test_transfer_diagnostics_offline_gate(tmp_path):
    from services.training.connectivity import Connectivity
    from services.training.hpc_profile_view import HPCProfileView
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    login, transfer = Mock(host_alias="login"), Mock(host_alias="transfer")
    transfer.run.side_effect = ["operator", "passed"]
    view = HPCProfileView(profile, login, {}, transfer_transport=transfer, transfer_root="/gpfs/data")
    provider = Mock()
    provider.name = "marenostrum5"
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: provider, profile_view=view,
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    url = "/hpc/transfer-diagnostics"
    assert client.post(url).status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.post(url).status_code == 409
    transfer.run.assert_not_called()
    client.post("/connectivity", json={"remote_enabled": True})
    result = client.post(url)
    assert result.status_code == 200 and result.json()["identity"] == "operator"
    assert not result.json()["transfer_authorized"]
    assert transfer.run.call_count == 2
    login.run.assert_not_called()


def test_runtime_inventory_requires_auth_and_online(tmp_path):
    import json
    from services.training.connectivity import Connectivity
    from services.training.hpc_profile_view import HPCProfileView, _CANDIDATE_PACKAGES
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    transport = Mock(host_alias="login")
    transport.run.return_value = json.dumps({"python": "3.11.5", "packages": _CANDIDATE_PACKAGES})
    provider = Mock()
    provider.name = "marenostrum5"
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: provider, profile_view=HPCProfileView(profile, transport, {}),
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    url = "/hpc/runtime-inventory"
    assert client.post(url).status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.post(url).status_code == 409
    transport.run.assert_not_called()
    client.post("/connectivity", json={"remote_enabled": True})
    result = client.post(url)
    assert result.status_code == 200 and result.json()["status"] == "matches_candidate"
    assert not result.json()["runtime_verified"]
    transport.run.assert_called_once()
    provider.submit.assert_not_called()


def test_wheelhouse_catalog_is_local_authenticated_and_path_free(tmp_path):
    from services.training.native_inputs import NativeInputs
    from services.training.connectivity import Connectivity
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    native = NativeInputs(store.path)
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: Mock(name="provider"), native_inputs=native,
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    assert client.get("/runtime/wheelhouses").status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.get("/runtime/wheelhouses").json() == {"enabled": True, "wheelhouses": []}
    assert client.post("/runtime/wheelhouses", json={"path": "/private"}).status_code == 405
    assert client.get("/source/revisions").json() == {"enabled": True, "sources": []}
    assert client.post("/source/revisions", json={"path": "/private"}).status_code == 405


def test_runtime_transfer_requires_explicit_review_and_online(tmp_path):
    from services.training.connectivity import Connectivity
    profile = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/python", "/runs", 2, 60, 16, 128)
    store = ExperimentStore(tmp_path / "db")
    queue = Mock()
    queue.enqueue.return_value = 7
    app = create_app(token="x"*40, store=store, profile=profile, datasets={},
                     provider_factory=lambda _: Mock(), runtime_queue=queue,
                     connectivity=Connectivity(store.path))
    client = TestClient(app)
    url = "/runtime/transfers"
    request = {"input_id": "native-wheelhouse-"+"a"*64, "confirmed": True, "quota_reviewed": True}
    assert client.post(url, json=request).status_code == 401
    client.headers["Authorization"] = "Bearer " + "x"*40
    assert client.post(url, json=request).status_code == 409
    queue.enqueue.assert_not_called()
    client.post("/connectivity", json={"remote_enabled": True})
    assert client.post(url, json={"input_id": request["input_id"], "confirmed": True}).status_code == 422
    queue.enqueue.assert_not_called()
    result = client.post(url, json=request)
    assert result.status_code == 202 and result.json()["task_id"] == 7
    queue.enqueue.assert_called_once_with(request["input_id"], confirmed=True, quota_reviewed=True)
    assert client.post(url+"/7/verify", json={"remote_stopped": False}).status_code == 422
    queue.request_verify.assert_not_called()
    assert client.post(url+"/7/verify", json={"remote_stopped": True}).status_code == 202
    queue.request_verify.assert_called_once_with(7, remote_stopped=True)

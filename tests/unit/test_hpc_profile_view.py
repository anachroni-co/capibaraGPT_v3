from unittest.mock import Mock
from training.hpc.cluster_config import ClusterConfig
from services.training.hpc_profile_view import HPCProfileView


def setup():
    p=ClusterConfig("account","acc","qos","/repo","/venv/python","/runs",2,60,16,128,480)
    t=Mock(host_alias="mn5")
    return HPCProfileView(p,t,{"corpus":"/private/data"}),t


def test_profile_no_credentials_or_dataset_paths():
    v,t=setup()
    d=v.describe()
    assert d["ssh_alias"]=="mn5" and not d["editable"]
    assert d["dataset_ids"]==["corpus"]
    assert "/private/data" not in str(d)
    t.run.assert_not_called()


def test_read_only_preflight():
    v,t=setup()
    t.run.side_effect=["","acc*\n",""]
    result=v.preflight()
    assert result["ready_for_review"]
    assert not result["submission_authorized"]
    assert not result["account_qos_verified"]
    assert [c.args[0][0] for c in t.run.call_args_list]==["sh","sinfo","sh"]


def test_wrong_partition_not_ready():
    v,t=setup()
    t.run.side_effect=["","other\n",""]
    assert not v.preflight()["ready_for_review"]


def test_errors_redacted():
    v,t=setup()
    t.run.side_effect=RuntimeError("private credentials")
    result=v.preflight()
    assert not result["ready_for_review"]
    assert "private credentials" not in str(result)


def test_discovery_only_current_user():
    v,t=setup()
    t.run.side_effect=["nct123\n","mn5|nct123|project|acc|normal,debug\nmn5|other|secret|acc|normal\n","acc*\ncpu\n"]
    result=v.discover()
    assert result["user"]=="nct123"
    assert result["associations"]==[{"cluster":"mn5","account":"project","partition":"acc","qos":["normal","debug"]}]
    assert result["visible_partitions"]==["acc","cpu"]
    assert not result["submission_authorized"]
    assert not result["allocation_balance_verified"]
    assert [c.args[0][0] for c in t.run.call_args_list]==["id","sacctmgr","sinfo"]


def test_discovery_stops_without_verified_identity():
    v,t=setup()
    t.run.side_effect=RuntimeError("sensitive diagnostic")
    result=v.discover()
    assert result["user"] is None
    assert result["checks"]=={"identity":"unavailable"}
    assert "sensitive diagnostic" not in str(result)
    assert t.run.call_count==1


def test_discovery_malformed_associations_fail_closed():
    v,t=setup()
    t.run.side_effect=["nct123","mn5|nct123|project|acc|bad value","acc"]
    result=v.discover()
    assert result["checks"]["associations"]=="unavailable"
    assert result["associations"]==[]
    assert result["visible_partitions"]==["acc"]


def test_software_inventory_filters_and_groups():
    v, transport = setup()
    transport.run.return_value = """load bsc/1.0 (PATH, MANPATH)
cuda/12.2 (D) cuda/12.8 cuda/13.2
python/3.12.1 python/3.11.5-gcc
nccl/2.24.3-1 cudnn/9.10.0-cuda12
singularity/4.1.5 colabfold/1.5.5-conda_jax0.4.30
unrelated/1.0 cuda/12.2 /private/location"""
    result = v.software()
    assert result["status"] == "passed"
    assert result["modules"]["cuda"] == ["cuda/12.2", "cuda/12.8", "cuda/13.2"]
    assert result["modules"]["colabfold"] == ["colabfold/1.5.5-conda_jax0.4.30"]
    assert "unrelated" not in result["modules"]
    assert "/private/location" not in str(result)
    assert not result["runtime_verified"] and not result["submission_authorized"]
    transport.run.assert_called_once_with(["bash", "-lc", "LC_ALL=C TERM=dumb module -t avail 2>&1"])


def test_software_inventory_timeout_redacted():
    import subprocess
    v, transport = setup()
    transport.run.side_effect = subprocess.TimeoutExpired("private", 30)
    result = v.software()
    assert result["reason"] == "ssh_timeout"
    assert result["modules"] == {}
    assert "private" not in str(result)


def test_software_inventory_bounded():
    v, transport = setup()
    transport.run.return_value = "x" * 262145
    assert v.software()["status"] == "unavailable"


def test_software_inventory_includes_python_module_prerequisites():
    v, transport = setup()
    transport.run.return_value = """mkl/2025.2 (D) hdf5/1.14.1-2 (D)
hdf5/1.14.1-2-gcc hdf5/1.14.1-2 mkl/2025.2
python/3.11.5-gcc cuda/12.6
hdf5view/3.3.3 other/1.0 /private/location"""
    result = v.software()
    assert result["status"] == "passed"
    assert result["modules"]["mkl"] == ["mkl/2025.2"]
    assert result["modules"]["hdf5"] == ["hdf5/1.14.1-2", "hdf5/1.14.1-2-gcc"]
    assert result["modules"]["python"] == ["python/3.11.5-gcc"]
    assert "hdf5view" not in result["modules"]
    assert "other" not in result["modules"]
    assert "/private/location" not in str(result)
    assert not result["runtime_verified"]
    assert not result["profile_modified"]
    assert not result["submission_authorized"]
    transport.run.assert_called_once_with(
        ["bash", "-lc", "LC_ALL=C TERM=dumb module -t avail 2>&1"]
    )

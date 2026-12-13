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

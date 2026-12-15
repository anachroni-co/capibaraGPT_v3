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

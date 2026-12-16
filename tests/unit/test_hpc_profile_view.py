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


def test_module_details_python_prerequisites_are_read_only():
    v, transport = setup()
    transport.run.return_value = """
/apps/ACC/modulefiles/environment/python/3.11.5-gcc.lua:
conflict("python")
conflict("anaconda")
prereq("mkl")
prereq("hdf5")
prereq("mkl")
depends_on("cuda/12.6")
family("python")
setenv("PYTHONHOME","/private/path")
"""
    result = v.inspect_module("python/3.11.5-gcc")
    assert result["status"] == "passed"
    assert result["prerequisites"] == ["hdf5", "mkl"]
    assert result["dependencies"] == ["cuda/12.6"]
    assert result["conflicts"] == ["anaconda", "python"]
    assert result["families"] == ["python"]
    assert not result["manual_review_required"]
    assert not result["runtime_verified"]
    assert not result["profile_modified"]
    assert not result["submission_authorized"]
    assert "/private" not in str(result)
    transport.run.assert_called_once_with(["bash", "-lc",
        'LC_ALL=C TERM=dumb module show "$1" 2>&1', "studio-module", "python/3.11.5-gcc"])


def test_module_details_rejects_unsafe_requests_before_ssh():
    v, transport = setup()
    for name in ("python", "python/../x", "python/3;echo", "/etc/passwd",
                 "python/3\nid", "other/1", "python/" + "a" * 129, None, []):
        try:
            v.inspect_module(name)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid module name accepted")
    transport.run.assert_not_called()


def test_module_details_marks_unsupported_declarations_for_review():
    v, transport = setup()
    transport.run.return_value = """
/apps/ACC/modulefiles/environment/python/3.11.5-gcc.lua:
prereq("mkl","hdf5/1.14.1-2")
prereq_any("gcc","intel")
depends_on(pathJoin("private","data"))
load("other/1")
conflict("/private/secret")
"""
    result = v.inspect_module("python/3.11.5-gcc")
    assert result["status"] == "passed"
    assert result["manual_review_required"]
    assert result["prerequisites"] == ["hdf5/1.14.1-2", "mkl"]
    assert result["dependencies"] == []
    assert result["conflicts"] == []
    assert "private" not in str(result)


def test_module_details_invalid_metadata_and_errors_are_redacted():
    import subprocess
    v, transport = setup()
    for raw in ("unknown module /private/path", "/apps/python/other.lua:\nprereq(\"mkl\")",
                "x" * 262145):
        transport.run.return_value = raw
        result = v.inspect_module("python/3.11.5-gcc")
        assert result["status"] == "unavailable"
        assert result["manual_review_required"]
        assert "private" not in str(result)
    transport.run.side_effect = subprocess.TimeoutExpired("private", 30)
    assert v.inspect_module("python/3.11.5-gcc")["reason"] == "ssh_timeout"
    transport.run.side_effect = subprocess.CalledProcessError(1, "private")
    assert v.inspect_module("python/3.11.5-gcc")["reason"] == "remote_command_failed"


def _module_batch(entries):
    return "\n".join("__CAPIBARA_MODULE_DETAIL__ " + name + "\n/apps/" + name + ".lua:\n" + body
                     for name, body in entries)


def test_module_preview_orders_explicit_prerequisites():
    v, transport = setup()
    names = ["python/3.11.5-gcc", "mkl/2025.2", "hdf5/1.14.1-2"]
    transport.run.return_value = _module_batch([
        (names[0], 'prereq("mkl")\nprereq("hdf5")\nconflict("python")'),
        (names[1], ""), (names[2], 'prereq("mkl")')])
    result = v.preview_modules(names)
    assert result["status"] == "preview"
    assert result["order"] == [names[1], names[2], names[0]]
    assert result["issues"] == []
    assert not result["runtime_verified"] and not result["submission_authorized"]
    args = transport.run.call_args.args[0]
    assert args[:2] == ["bash", "-lc"]
    assert 'module show "$name"' in args[2]
    assert args[3:] == ["studio-module-preview", *names]
    assert not any(name in args[2] for name in names)


def test_module_preview_blocks_missing_ambiguous_conflict_and_cycle():
    v, transport = setup()
    names = ["python/3.11.5-gcc", "python/3.12.1", "mkl/2025.2", "cuda/12.6"]
    transport.run.return_value = _module_batch([
        (names[0], 'prereq("hdf5")\nconflict("cuda")'),
        (names[1], 'prereq("mkl")'),
        (names[2], 'prereq("python")'),
        (names[3], 'prereq("cuda/12.6")')])
    result = v.preview_modules(names)
    assert result["status"] == "blocked" and result["order"] == []
    assert {issue["kind"] for issue in result["issues"]} == {
        "missing", "ambiguous", "conflict", "multiple_versions", "cycle"}
    assert not result["submission_authorized"]


def test_module_preview_rejects_bad_selection_and_partial_metadata():
    v, transport = setup()
    for names in ([], ["cuda/12.6"] * 2, ["cuda/12.6;id"], ["cuda/" + str(i) for i in range(9)], "cuda/12.6"):
        try:
            v.preview_modules(names)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid selection accepted")
    transport.run.assert_not_called()
    names = ["hdf5/1.14.1-2", "mkl/2025.2"]
    transport.run.return_value = _module_batch([(names[0], "")])
    assert v.preview_modules(names)["status"] == "unavailable"
    transport.run.return_value = _module_batch([(names[0], ""), (names[1], ""), (names[0], "")])
    assert v.preview_modules(names)["status"] == "unavailable"
    transport.run.return_value = _module_batch([(names[0], 'prereq_any("a","b")'), (names[1], "")])
    result = v.preview_modules(names)
    assert result["status"] == "blocked" and result["order"] == []
    assert result["issues"] == [{"kind": "manual_review", "module": names[0]}]


def test_transfer_diagnostics_uses_dedicated_alias_and_read_only_root_check():
    v, login = setup()
    transfer = Mock(host_alias="mn5-transfer")
    transfer.run.side_effect = ["operator", "passed"]
    v.transfer_transport = transfer
    v.transfer_root = "/gpfs/approved"
    result = v.transfer_diagnostics()
    assert result["status"] == "partial"
    assert result["transfer_alias"] == "mn5-transfer"
    assert result["identity"] == "operator"
    assert result["checks"] == {"identity": "passed", "approved_dataset_root": "passed"}
    assert not result["quota_verified"] and not result["transfer_authorized"]
    login.run.assert_not_called()
    assert transfer.run.call_args_list[0].args[0] == ["id", "-un"]
    args = transfer.run.call_args_list[1].args[0]
    assert args[:2] == ["sh", "-c"]
    assert args[-1] == "/gpfs/approved"
    assert "realpath" in args[2] and "test -w" in args[2]
    transfer.upload_file_new.assert_not_called()
    assert "/gpfs/approved" not in str(result)


def test_transfer_diagnostics_does_not_fall_back_to_login():
    v, login = setup()
    assert v.transfer_diagnostics()["reason"] == "dedicated_alias_not_configured"
    v.transfer_transport = login
    assert v.transfer_diagnostics()["reason"] == "dedicated_alias_not_configured"
    login.run.assert_not_called()


def test_transfer_diagnostics_redacts_failure_and_never_uses_invalid_root():
    v, login = setup()
    transfer = Mock(host_alias="transfer")
    v.transfer_transport = transfer
    v.transfer_root = "/gpfs/../private"
    transfer.run.return_value = "operator"
    result = v.transfer_diagnostics()
    assert result["checks"]["approved_dataset_root"] == "not_configured"
    transfer.run.assert_called_once_with(["id", "-un"])
    transfer.run.side_effect = RuntimeError("private/known_hosts")
    result = v.transfer_diagnostics()
    assert result["checks"] == {"identity": "unavailable"}
    assert "private" not in str(result)
    login.run.assert_not_called()


def test_runtime_inventory_matches_candidate_without_claiming_gpu():
    import json
    from services.training.hpc_profile_view import _CANDIDATE_PACKAGES
    v, transport = setup()
    transport.run.return_value = json.dumps({"python": "3.11.5", "packages": _CANDIDATE_PACKAGES})
    result = v.runtime_inventory()
    assert result["status"] == "matches_candidate"
    assert result["python_matches"]
    assert all(row["status"] == "matches" for row in result["packages"])
    assert not result["imports_verified"] and not result["gpu_verified"]
    assert not result["runtime_verified"] and not result["submission_authorized"]
    args = transport.run.call_args.args[0]
    assert args[:4] == ["/venv/python", "-I", "-B", "-c"]
    assert "importlib.metadata" in args[4]
    assert "import jax" not in args[4]


def test_runtime_inventory_detects_missing_and_incompatible_packages():
    import json
    from services.training.hpc_profile_view import _CANDIDATE_PACKAGES
    v, transport = setup()
    versions = {**_CANDIDATE_PACKAGES, "flax": None, "jax": "0.4.30"}
    transport.run.return_value = json.dumps({"python": "3.9.21", "packages": versions})
    result = v.runtime_inventory()
    assert result["status"] == "blocked" and not result["python_matches"]
    rows = {row["package"]: row["status"] for row in result["packages"]}
    assert rows["flax"] == "missing" and rows["jax"] == "mismatch"
    assert not result["runtime_verified"]


def test_runtime_inventory_fails_closed_and_redacts():
    import json
    import subprocess
    from services.training.hpc_profile_view import _CANDIDATE_PACKAGES
    v, transport = setup()
    for raw in ("x" * 16385, "private path", json.dumps({"python": "3.11.5", "packages": {}}),
                json.dumps({"python": "3.11.5", "packages": {**_CANDIDATE_PACKAGES, "jax": "/private"}})):
        transport.run.return_value = raw
        result = v.runtime_inventory()
        assert result["status"] == "unavailable"
        assert not result["runtime_verified"]
        assert "private" not in str(result)
    transport.run.side_effect = subprocess.CalledProcessError(1, "/private/python")
    assert v.runtime_inventory()["reason"] == "configured_python_unavailable"

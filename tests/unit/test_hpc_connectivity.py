from unittest.mock import Mock
import pytest
from services.training.connectivity import Connectivity,GuardedTransport


def test_default_offline_and_persistence(tmp_path):
    p=tmp_path/"db"
    c=Connectivity(p)
    assert c.enabled() is False
    c.set(True)
    assert Connectivity(p).enabled() is True
    c.set(False)
    assert Connectivity(p).enabled() is False


def test_all_transport_paths_guarded(tmp_path):
    policy=Connectivity(tmp_path/"db")
    remote=Mock()
    transport=GuardedTransport(remote,policy)
    for method in ("run","upload_new","upload_file_new"):
        with pytest.raises(RuntimeError,match="offline"):
            getattr(transport,method)("example")
        getattr(remote,method).assert_not_called()
    policy.set(True)
    transport.run(["sinfo"])
    remote.run.assert_called_once_with(["sinfo"])
    policy.set(False)
    with pytest.raises(RuntimeError):
        transport.run(["sinfo"])


def test_permission_is_not_reachability(tmp_path):
    c=Connectivity(tmp_path/"db")
    with pytest.raises(ValueError):
        c.set("true")
    assert c.set(True)["reachability"]=="not_checked"

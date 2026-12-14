from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic,sleep
from unittest.mock import Mock
import pytest
from services.training.remote_coordinator import RemoteCoordinator,CoordinatedProvider,RemoteBusy
from training.hpc.compute_provider import JobRef


def test_single_flight_and_cache():
    c=RemoteCoordinator()
    entered=Event()
    release=Event()
    def work():
        entered.set()
        assert release.wait(5)
        return {"points":[1]}
    fn=Mock(side_effect=work)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(c.read,"same",fn)
        assert entered.wait(5)
        b=pool.submit(c.read,"same",fn)
        release.set()
        assert a.result()==b.result()
    fn.assert_called_once()
    value=c.read("same",fn)
    value["points"].append(2)
    assert c.read("same",fn)=={"points":[1]}


def test_failure_not_cached():
    c=RemoteCoordinator()
    fn=Mock(side_effect=[RuntimeError("remote error"),42])
    with pytest.raises(RuntimeError):
        c.read("x",fn)
    assert c.read("x",fn)==42
    assert fn.call_count==2


def test_critical_invalidates_and_never_coalesces():
    c=RemoteCoordinator()
    fn=Mock(return_value=1)
    c.read("x",fn)
    action=Mock()
    c.critical(action)
    c.critical(action)
    assert action.call_count==2
    c.read("x",fn)
    assert fn.call_count==2


def test_old_inflight_read_not_cached_after_mutation():
    c=RemoteCoordinator()
    entered=Event()
    release=Event()
    def old():
        entered.set()
        assert release.wait(5)
        return 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        task=pool.submit(c.read,"x",old)
        assert entered.wait(5)
        c.critical(lambda:None)
        release.set()
        assert task.result()==1
    assert c.read("x",lambda:2)==2


def test_reader_capacity_and_reserved_critical_slot():
    c=RemoteCoordinator(readers=1,wait=1)
    entered=Event()
    release=Event()
    def old():
        entered.set()
        assert release.wait(5)
        return 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        task=pool.submit(c.read,"x",old)
        assert entered.wait(5)
        assert c.critical(lambda:42)==42
        with pytest.raises(RemoteBusy):
            c.read("y",lambda:2)
        release.set()
        assert task.result()==1


def test_shared_stdout_and_fresh_accounting():
    p=Mock(name="provider")
    p.name="marenostrum5"
    p.logs.return_value="stdout"
    c=CoordinatedProvider(p,RemoteCoordinator())
    ref=JobRef(p.name,"42")
    assert c.logs(ref)==c.logs(ref)
    p.logs.assert_called_once_with(ref,"out")
    c.accounting(ref)
    c.fresh_accounting(ref)
    assert p.accounting.call_count==2


def test_status_is_not_cached():
    p=Mock()
    p.name="marenostrum5"
    c=CoordinatedProvider(p,RemoteCoordinator())
    ref=JobRef(p.name,"42")
    c.status(ref)
    c.status(ref)
    assert p.status.call_count==2


def test_ttl_and_capacity():
    c=RemoteCoordinator(ttl=0,capacity=2)
    fn=Mock(return_value=1)
    c.read("x",fn)
    c.read("x",fn)
    assert fn.call_count==2
    for key in ("a","b","c"):
        c.read(key,fn)
    assert len(c.cache)==2

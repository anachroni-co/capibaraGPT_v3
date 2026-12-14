from unittest.mock import Mock
import pytest
from training.hpc.providers.google_tpu import TPUProfile,GoogleTPUPreflight
from training.hpc.compute_router import Target,Task,plan_route


def setup():
    p=TPUProfile("project-test","zone-a","node-a","v6e-64",64,640)
    c=Mock()
    c.get_node.return_value={"name":"projects/project-test/locations/zone-a/nodes/node-a","acceleratorType":"v6e-64","state":"READY"}
    return GoogleTPUPreflight(p,c),c


def test_ready_is_not_dispatch_authorization():
    p,c=setup()
    result=p.inspect()
    assert result["allocation_ready"]
    assert not result["runtime_verified"] and not result["dispatch_enabled"]
    assert plan_route(Task.PRETRAIN,"data",(p.capability(),),preferred=Target.GOOGLE_TPU).selected is None
    c.get_node.assert_called_once_with("projects/project-test/locations/zone-a/nodes/node-a")


def test_wrong_allocation_rejected():
    p,c=setup()
    c.get_node.return_value["acceleratorType"]="v5e-64"
    with pytest.raises(ValueError):
        p.inspect()


def test_budget_is_separate_and_bounded():
    p,c=setup()
    assert p.plan_budget(10)==640
    with pytest.raises(ValueError):
        p.plan_budget(11)
    c.get_node.assert_not_called()


def test_unknown_state_not_ready():
    p,c=setup()
    c.get_node.return_value["state"]="UNKNOWN"
    assert not p.inspect()["allocation_ready"]

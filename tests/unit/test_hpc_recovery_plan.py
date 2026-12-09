from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import pytest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.providers.marenostrum5 import Allocation
from training.hpc.recovery_plan import build_recovery_plan


def plan(state=JobState.TIMEOUT, step=20):
    profile = ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128,480)
    cfg = ExperimentConfig("/tokens","/runs/exp/checkpoints")
    return build_recovery_plan(profile,"exp",cfg,Allocation(1,30),attempt=2,
        parent_attempt=1,parent_status=JobStatus(JobRef("marenostrum5","42"),state,state.value),
        checkpoint_step=step)


def test_pinned_restore_paths():
    p = plan()
    assert p.configuration.restore_checkpoint == "/runs/exp/checkpoints/step-000000000020"
    assert p.configuration.checkpoint_dir == "/runs/exp/attempt-000002/checkpoints"
    assert p.gpu_minutes == 120
    with pytest.raises(ValueError):
        replace(p.configuration, checkpoint_dir="/runs/exp/checkpoints")
    with pytest.raises(ValueError):
        replace(p.configuration, restore_checkpoint="/tmp/latest")


@pytest.mark.parametrize("state",[JobState.RUNNING,JobState.PENDING,JobState.UNKNOWN,JobState.COMPLETED])
def test_nonrecoverable_state(state):
    with pytest.raises(ValueError):
        plan(state)


def test_checkpoint_beyond_target():
    with pytest.raises(ValueError):
        plan(step=100)


def test_recovery_budget_is_shared_and_atomic(tmp_path):
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    registry.reserve("exp",120,240)
    registry.record("exp","42")
    p = plan()
    def reserve(_):
        try:
            registry.reserve_recovery(p,240)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve,range(4))) == 1
    with pytest.raises(ValueError):
        registry.reserve("other",1,240)
    assert registry.confirmed_job("exp") == "42"


def test_recovery_requires_confirmed_parent(tmp_path):
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    registry.reserve("exp",120,240)
    with pytest.raises(ValueError):
        registry.reserve_recovery(plan(),240)

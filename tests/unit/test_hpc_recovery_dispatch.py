from unittest.mock import Mock
import pytest
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.providers.marenostrum5 import Allocation, MareNostrumProvider
from training.hpc.remote.slurm_client import SlurmClient


def setup_provider(tmp_path):
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    registry.reserve("exp", 120, 480)
    registry.record("exp", "42")
    profile = ClusterConfig("acct","acc","qos","/repo","/venv/python","/runs",2,60,16,128,480)
    transport = Mock()
    transport.run.return_value = "ready"
    provider = MareNostrumProvider(profile, transport, registry,
        lambda _: (ExperimentConfig("/tokens","/runs/exp/checkpoints"), Allocation(1,30)))
    provider.slurm = Mock()
    provider.slurm.recovery_parent.return_value = JobStatus(JobRef("marenostrum5","42"),JobState.TIMEOUT,"TIMEOUT","0:0")
    provider.slurm.submit.return_value = "43"
    return provider, registry, transport


def test_recovery_receipt_and_isolated_paths(tmp_path):
    provider, registry, transport = setup_provider(tmp_path)
    ref = provider.submit_recovery("exp",20)
    assert ref.scheduler_id == "43"
    assert registry.confirmed_job("exp") == "42"
    assert provider.reconcile_recovery("exp",2) == ref
    assert registry.owns("43") and registry.owns("42")
    assert provider._job_root(ref) == "/runs/exp/attempt-000002"
    assert "--no-requeue" in provider.slurm.submit.call_args.args[0]
    assert provider.slurm.recovery_parent.call_count == 2
    with pytest.raises(ValueError):
        provider.submit_recovery("exp",20)
    provider.slurm.submit.assert_called_once()


def test_uncertain_recovery_never_retries(tmp_path):
    provider, registry, _ = setup_provider(tmp_path)
    provider.slurm.submit.side_effect = TimeoutError("lost response")
    with pytest.raises(TimeoutError):
        provider.submit_recovery("exp",20)
    assert provider.reconcile_recovery("exp",2) is None
    with pytest.raises(ValueError):
        provider.submit_recovery("exp",20)
    provider.slurm.submit.assert_called_once()


def test_missing_checkpoint_blocks_submission(tmp_path):
    provider, registry, transport = setup_provider(tmp_path)
    transport.run.return_value = ""
    with pytest.raises(ValueError):
        provider.submit_recovery("exp",20)
    provider.slurm.submit.assert_not_called()


@pytest.mark.parametrize("record",["JobId=42 JobState=RUNNING Requeue=0",
    "JobId=42 JobState=TIMEOUT Requeue=1","JobId=43 JobState=TIMEOUT Requeue=0"])
def test_controller_rejects_unsafe_parent(record):
    transport = Mock()
    transport.run.return_value = record
    with pytest.raises(ValueError):
        SlurmClient(transport).recovery_parent(JobRef("marenostrum5","42"))


def test_controller_requires_accounting_agreement():
    transport = Mock()
    transport.run.side_effect = ["JobId=42 JobState=TIMEOUT Requeue=0", "", "42|TIMEOUT|0:0"]
    assert SlurmClient(transport).recovery_parent(JobRef("marenostrum5","42")).state == JobState.TIMEOUT


@pytest.mark.parametrize("requeue", ["1", "2", "unknown", None])
def test_requeue_rejected_even_with_matching_terminal_accounting(requeue):
    transport = Mock()
    record = "JobId=42 JobState=TIMEOUT"
    if requeue is not None:
        record += f" Requeue={requeue}"
    # All other evidence is valid, so only the requeue gate can reject this.
    transport.run.side_effect = [record, "", "42|TIMEOUT|0:0"]
    with pytest.raises(ValueError, match="non-requeueable"):
        SlurmClient(transport).recovery_parent(JobRef("marenostrum5","42"))
    transport.run.assert_called_once_with(["scontrol","show","job","-o","42"])


def test_disagreement_between_controller_and_accounting():
    transport = Mock()
    transport.run.side_effect = ["JobId=42 JobState=TIMEOUT Requeue=0", "", "42|COMPLETED|0:0"]
    with pytest.raises(ValueError, match="do not agree"):
        SlurmClient(transport).recovery_parent(JobRef("marenostrum5","42"))

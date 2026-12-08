from unittest.mock import Mock, patch
import sqlite3
import pytest
from training.hpc.remote.ssh_client import SSHClient
from training.hpc.remote.slurm_client import SlurmClient
from training.hpc.compute_provider import JobRef, JobState
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.cluster_config import ClusterConfig
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.providers.marenostrum5 import MareNostrumProvider, Allocation


def test_transport_quotes_and_checks_host():
    with patch("training.hpc.remote.ssh_client.subprocess.run") as run:
        SSHClient("mn5").run(["cat", "/tmp/a; echo bad"])
        args = run.call_args.args[0]
        assert "StrictHostKeyChecking=yes" in args
        assert args[-1] == "cat '/tmp/a; echo bad'"


def test_status_accounting():
    transport = Mock()
    transport.run.side_effect = ["", "42|OUT_OF_MEMORY|1:0\n"]
    assert SlurmClient(transport).status(JobRef("marenostrum5", "42")).state == JobState.FAILED


def test_submission_is_not_retried(tmp_path):
    p = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/bin/python", "/runs", 2, 60, 16, 128)
    cfg = ExperimentConfig("/tokens", "/runs/exp/checkpoints")
    transport = Mock()
    transport.run.side_effect = ["", TimeoutError("uncertain submission")]
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    provider = MareNostrumProvider(p, transport, registry, lambda _: (cfg, Allocation(1, 30)))
    with pytest.raises(TimeoutError):
        provider.submit("exp")
    with pytest.raises(sqlite3.IntegrityError):
        provider.submit("exp")
    assert transport.run.call_count == 2


def test_reject_unknown_job(tmp_path):
    p = ClusterConfig("acct", "acc", "qos", "/repo", "/venv/bin/python", "/runs", 2, 60, 16, 128)
    transport = Mock()
    provider = MareNostrumProvider(p, transport, ExperimentRegistry(tmp_path / "jobs.db"), Mock())
    with pytest.raises(ValueError):
        provider.cancel(JobRef("marenostrum5", "42"))
    transport.run.assert_not_called()

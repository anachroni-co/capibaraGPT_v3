from unittest.mock import patch, Mock
from training.hpc.slurm_launcher import SlurmConfig, SlurmLauncher


def test_empty_queue_is_not_success():
    with patch("training.hpc.slurm_launcher.subprocess.run", side_effect=[
        Mock(stdout=""), Mock(stdout="")
    ]):
        assert SlurmLauncher(SlurmConfig()).get_status(123)["status"] == "UNKNOWN"


def test_accounting_preserves_failure():
    with patch("training.hpc.slurm_launcher.subprocess.run", side_effect=[
        Mock(stdout=""), Mock(stdout="123|FAILED|1:0\n")
    ]):
        result = SlurmLauncher(SlurmConfig()).get_status(123)
        assert result["state"] == "FAILED"
        assert result["exit_code"] == "1:0"


def test_accounting_preserves_cancellation():
    with patch("training.hpc.slurm_launcher.subprocess.run", side_effect=[
        Mock(stdout=""), Mock(stdout="123|CANCELLED by 42|0:15\n")
    ]):
        assert SlurmLauncher(SlurmConfig()).get_status(123)["state"] == "CANCELLED"

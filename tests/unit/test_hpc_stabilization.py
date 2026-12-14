import subprocess
import sys
from unittest.mock import Mock
from training.hpc.remote.slurm_client import SlurmClient
from training.hpc.compute_provider import JobRef, JobState


def test_completed_job_falls_back_to_accounting():
    transport = Mock()
    transport.run.side_effect = [subprocess.CalledProcessError(1, ["squeue"]),
                                 "42|COMPLETED|0:0\n"]
    assert SlurmClient(transport).status(JobRef("marenostrum5", "42")).state == JobState.COMPLETED


def test_bootstrap_does_not_import_optional_services():
    subprocess.run([sys.executable, "-c",
        "import sys; import training.hpc.jax_distributed; import services; "
        "assert 'jax' not in sys.modules; assert 'services.tts' not in sys.modules; "
        "assert 'training.unified_consensus' not in sys.modules"], check=True)

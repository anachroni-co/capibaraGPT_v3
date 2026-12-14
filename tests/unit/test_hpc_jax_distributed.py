from unittest.mock import Mock
import pytest
from training.hpc.jax_distributed import RuntimeTopology, initialize_jax


def env(**kwargs):
    return dict(SLURM_JOB_ID="123", SLURM_NTASKS="2", SLURM_NNODES="2",
                SLURM_PROCID="1", SLURM_LOCALID="0") | kwargs


def test_local_runtime():
    jax = Mock()
    jax.process_count.return_value = 1
    jax.process_index.return_value = 0
    assert initialize_jax({}, jax_module=jax) == RuntimeTopology(1, 0)
    jax.distributed.initialize.assert_not_called()


def test_slurm_runtime_initializes_before_device_queries(monkeypatch):
    monkeypatch.setenv("CAPIBARA_LOCAL_DEVICE_COUNT", "4")
    jax = Mock()
    jax.process_count.return_value = 2
    jax.process_index.return_value = 1
    assert initialize_jax(env(), jax_module=jax) == RuntimeTopology(2, 1)
    jax.distributed.initialize.assert_called_once_with(
        cluster_detection_method="slurm", num_processes=2, process_id=1,
        local_device_ids=[0, 1, 2, 3]
    )
    assert jax.mock_calls[0][0] == "distributed.initialize"


@pytest.mark.parametrize("overrides", [
    {"SLURM_NTASKS": "8"}, {"SLURM_LOCALID": "1"}, {"SLURM_PROCID": "2"}
])
def test_invalid_topology(overrides):
    jax = Mock()
    with pytest.raises(ValueError):
        initialize_jax(env(**overrides), jax_module=jax)
    jax.distributed.initialize.assert_not_called()


def test_runtime_mismatch():
    jax = Mock()
    jax.process_count.return_value = 1
    jax.process_index.return_value = 0
    with pytest.raises(RuntimeError):
        initialize_jax(env(), jax_module=jax)

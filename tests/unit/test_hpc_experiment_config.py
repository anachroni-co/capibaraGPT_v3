import json
import pytest
from training.hpc.experiment_config import ExperimentConfig


def test_load_config(tmp_path):
    p = tmp_path / "experiment.json"
    p.write_text(json.dumps({"dataset_dir": str(tmp_path / "data"),
                             "checkpoint_dir": str(tmp_path / "checkpoints")}))
    assert ExperimentConfig.load(p).devices_per_node == 4


@pytest.mark.parametrize("kwargs", [
    {"accumulation": 0}, {"preset": "7B"}, {"seed": -1},
    {"learning_rate": float("nan")}, {"dataset_dir": "gs://bucket/data"},
])
def test_invalid_config(kwargs):
    values = {"dataset_dir": "/data", "checkpoint_dir": "/checkpoints"} | kwargs
    with pytest.raises(ValueError):
        ExperimentConfig(**values)

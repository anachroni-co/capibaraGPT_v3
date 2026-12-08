from concurrent.futures import ThreadPoolExecutor
from training.hpc.experiment_registry import ExperimentRegistry
import pytest


def test_budget_serializes_parallel_submissions(tmp_path):
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    def reserve(i):
        try:
            registry.reserve(str(i), 60, 100)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(4))) == 1


def test_confirmed_receipt_and_event_history(tmp_path):
    registry = ExperimentRegistry(tmp_path / "jobs.db")
    registry.reserve("exp", 60, 100)
    assert registry.confirmed_job("exp") is None
    registry.record("exp", "42")
    assert registry.confirmed_job("exp") == "42"
    assert [r["event"] for r in registry.history("exp")] == ["RESERVED", "CONFIRMED"]
    with pytest.raises(RuntimeError):
        registry.record("exp", "43")

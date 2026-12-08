from training.hpc.accounting import parse_accounting
from training.hpc.checkpoint_inventory import parse_inventory
from services.training.experiment_analysis import summarize


def test_gpu_hours():
    row = parse_accounting("42|1800|cpu=16,gres/gpu=4|COMPLETED\n", "42")
    assert row["allocated_gpu_hours"] == 2
    assert parse_accounting("42|1800|cpu=16|RUNNING", "42")["allocated_gpu_hours"] is None
    assert parse_accounting("43|1800|gres/gpu=4|COMPLETED", "42") is None


def test_inventory():
    rows = parse_inventory("step-000000000010/training_metadata.json\n../bad\nstep-000000000020/training_metadata.json")
    assert [r["step"] for r in rows] == [20, 10]
    assert not rows[0]["restore_verified"]


def test_flags():
    points = [{"step": i, "loss": 1 if i < 15 else 3,
               "tokens_per_second": 100 if i < 15 else 20} for i in range(20)]
    assert set(summarize(points)["flags"]) == {"loss_increase", "throughput_drop"}
    assert summarize([])["latest"] is None

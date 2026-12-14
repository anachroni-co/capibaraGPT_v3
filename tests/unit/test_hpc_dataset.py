import numpy as np
import pytest
from training.hpc.distributed_dataset import DistributedTokenDataset


def test_disjoint_ranks_and_deterministic_cursor(tmp_path):
    np.save(tmp_path / "tokens.npy", np.arange(33))
    a = DistributedTokenDataset(tmp_path, 4, 2, 2, 0, 100)
    b = DistributedTokenDataset(tmp_path, 4, 2, 2, 1, 100)
    assert a.fingerprint == b.fingerprint
    x, y = a.batch(0)
    assert np.array_equal(y, x + 1)
    assert set(x.ravel()).isdisjoint(b.batch(0)[0].ravel())
    assert np.array_equal(a.batch(1)[0], a.batch(1)[0])
    assert np.array_equal(a.batch(2)[0], x)


def test_too_small_dataset(tmp_path):
    np.save(tmp_path / "tokens.npy", np.arange(5))
    with pytest.raises(ValueError):
        DistributedTokenDataset(tmp_path, 4, 2, 2, 0, 100)

import numpy as np
import pytest


def test_native_optimizer_step_and_checkpoint(tmp_path):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    from models.lmtp_flax import SlimFlaxModel
    from training.hpc.jax_distributed import data_parallel_mesh
    from training.hpc.jax_trainer import build_train_step, global_microbatches
    from training.hpc.distributed_dataset import DistributedTokenDataset
    from training.hpc.jax_checkpoint import save_full_state, restore_full_state
    from jax.sharding import NamedSharding, PartitionSpec as P

    model = SlimFlaxModel(hidden_size=16, num_layers=2, num_heads=2,
                         intermediate_size=32, vocab_size=32, max_seq_len=8,
                         mamba_every_n=2, mamba_d_state=4, mamba_d_conv=2)
    key = jax.random.PRNGKey(0)
    mesh = data_parallel_mesh()
    rep = NamedSharding(mesh, P())
    state = TrainState.create(apply_fn=model.apply,
        params=model.init(key, jnp.ones((1, 4), dtype=jnp.int32))["params"],
        tx=optax.adamw(0.001))
    state = jax.device_put(state, rep)
    np.save(tmp_path / "tokens.npy", np.arange(65) % 32)
    dataset = DistributedTokenDataset(tmp_path, 4, jax.local_device_count(), 1, 0, 32)
    ids, labels = global_microbatches(dataset, 0, 2, mesh)
    step = build_train_step(model, mesh, 2)
    updated, loss = step(state, ids, labels, jax.device_put(key, rep))
    assert int(updated.step) == 1
    assert np.isfinite(float(loss))
    assert any(not np.array_equal(a, b) for a, b in zip(
        jax.tree_util.tree_leaves(state.params), jax.tree_util.tree_leaves(updated.params)))
    meta = {"dataset": dataset.fingerprint, "seed": 0, "accumulation": 2}
    save_full_state(tmp_path / "checkpoint", updated, meta)
    restored = restore_full_state(tmp_path / "checkpoint", state, meta)
    for a, b in zip(jax.tree_util.tree_leaves(updated), jax.tree_util.tree_leaves(restored)):
        np.testing.assert_array_equal(a, b)

    ids2, labels2 = global_microbatches(dataset, 1, 2, mesh)
    key2 = jax.device_put(jax.random.fold_in(key, 1), rep)
    continuous, loss_a = step(updated, ids2, labels2, key2)
    resumed, loss_b = step(restored, ids2, labels2, key2)
    np.testing.assert_allclose(loss_a, loss_b, rtol=1e-6, atol=1e-7)
    for a, b in zip(jax.tree_util.tree_leaves(continuous), jax.tree_util.tree_leaves(resumed)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError):
        restore_full_state(tmp_path / "checkpoint", state, {**meta, "seed": 1})

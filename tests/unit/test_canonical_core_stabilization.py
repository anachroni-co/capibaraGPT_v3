import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
optax = pytest.importorskip("optax")

from models.lmtp_flax import FlaxMambaBlock
from training.lmtp_flax_trainer import _heads_only_mask, _make_optimizer, LMTPTrainConfig


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_mamba_forward_backward(dtype):
    model = FlaxMambaBlock(hidden_size=8, d_state=4, dtype=dtype)
    x = jnp.ones((2, 8, 8), dtype=dtype)
    variables = model.init(jax.random.PRNGKey(0), x)
    def loss(params):
        return jnp.mean(model.apply(params, x).astype(jnp.float32) ** 2)
    value, grads = jax.jit(jax.value_and_grad(loss))(variables)
    assert bool(jnp.isfinite(value))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_optimizer_freezes_backbone():
    params = {"params": {"backbone": {"w": jnp.ones(2)}, "heads": {"w": jnp.ones(2)}}}
    cfg = LMTPTrainConfig(warmup_lr_steps=1, warmup_steps=4)
    tx = optax.multi_transform(
        {"train": _make_optimizer(cfg, 4), "freeze": optax.set_to_zero()},
        lambda p: jax.tree_util.tree_map(lambda v: "train" if v else "freeze", _heads_only_mask(p)),
    )
    state = tx.init(params)
    for _ in range(3):
        grads = jax.tree_util.tree_map(jnp.ones_like, params)
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    assert bool(jnp.all(params["params"]["backbone"]["w"] == 1))
    assert bool(jnp.any(params["params"]["heads"]["w"] != 1))

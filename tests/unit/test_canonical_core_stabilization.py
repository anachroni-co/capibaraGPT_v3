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


def test_native_hybrid_wrapper():
    from config.model_config import HybridModelConfig
    from models.lmtp_flax import create_lmtp_model
    cfg = HybridModelConfig(hidden_size=16, num_heads=2, num_layers=2,
                            vocab_size=32, max_position_embeddings=16,
                            ssm_state_size=4, dropout_rate=0.0)
    model = create_lmtp_model(backbone_config=cfg, n_head=2, dtype="float32")
    ids = jnp.ones((1, 8), dtype=jnp.int32)
    params = model.init(jax.random.PRNGKey(0), ids)
    logits, heads, hidden = model.apply(params, ids)
    assert logits.shape == (1, 8, 32)
    assert len(heads) == 2
    assert hidden.shape == (1, 8, 16)
    assert "mamba_0" in params["params"]["backbone"]
    assert "transformer_1" in params["params"]["backbone"]


def test_legacy_size_preset_fails_explicitly():
    from models.lmtp_flax import create_lmtp_model
    with pytest.raises(ValueError):
        create_lmtp_model("1.5b")

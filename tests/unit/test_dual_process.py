"""Tests for sub_models.experimental.dual_process (requires JAX/Flax)."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from sub_models.experimental.dual_process import DualProcessThinkingFinal  # noqa: E402

SMALL = dict(hidden_size=16, num_system1_heads=2, num_system2_heads=4, max_system2_cycles=3)


@pytest.fixture
def inputs():
    return jax.random.normal(jax.random.PRNGKey(1), (2, 5, 16))


def test_forward_shapes_and_metrics(inputs):
    model = DualProcessThinkingFinal(**SMALL, activation_threshold=0.0)
    params = model.init_params()
    out = model.apply(params, inputs)
    assert out["output"].shape == inputs.shape
    np.testing.assert_array_equal(out["metrics"]["system2_steps"], [3.0, 3.0])
    assert float(out["metrics"]["compute_savings"]) == 0.0


def test_system2_skipped_below_threshold(inputs):
    model = DualProcessThinkingFinal(**SMALL, activation_threshold=1.0)
    out = model.apply(model.init_params(), inputs)
    np.testing.assert_array_equal(out["metrics"]["system2_steps"], [0.0, 0.0])
    assert float(out["metrics"]["compute_savings"]) == 1.0


def test_training_mode_and_jit(inputs):
    model = DualProcessThinkingFinal(**SMALL)
    params = model.init_params()
    out = model.apply(params, inputs, training=True, rngs={"dropout": jax.random.PRNGKey(2)})
    assert out["output"].shape == inputs.shape
    jitted = jax.jit(lambda p, x: model.apply(p, x)["output"])
    assert jitted(params, inputs).shape == inputs.shape


def test_get_config_roundtrip():
    model = DualProcessThinkingFinal(**SMALL, activation_threshold=0.5)
    config = model.get_config()
    assert config["model_type"] == "dual_process_final"
    rebuilt = DualProcessThinkingFinal(**{k: v for k, v in config.items() if k != "model_type"})
    assert rebuilt.get_config() == config


def test_save_load_predict(tmp_path, inputs):
    model = DualProcessThinkingFinal(**SMALL, activation_threshold=0.0)
    params = model.init_params()
    expected = model.apply(params, inputs)["output"]
    path = tmp_path / "weights.msgpack"
    model.save_model(path, params)

    fresh = DualProcessThinkingFinal(**SMALL, activation_threshold=0.0)
    with pytest.raises(RuntimeError):
        fresh.predict(inputs)
    assert fresh.load_model(str(path)) is True
    np.testing.assert_allclose(fresh.predict(inputs), expected, atol=1e-5)
    # Unbatched input keeps its shape
    np.testing.assert_allclose(fresh.predict(np.asarray(inputs[0])), expected[0], atol=1e-5)


def test_load_model_failures(tmp_path):
    model = DualProcessThinkingFinal(**SMALL)
    assert model.load_model(str(tmp_path / "missing.msgpack")) is False

    path = tmp_path / "weights.msgpack"
    model.save_model(path, model.init_params())
    other = DualProcessThinkingFinal(**{**SMALL, "hidden_size": 32})
    assert other.load_model(str(path)) is False


def test_predict_rejects_wrong_dimension(tmp_path):
    model = DualProcessThinkingFinal(**SMALL)
    path = tmp_path / "weights.msgpack"
    model.save_model(path, model.init_params())
    assert model.load_model(str(path))
    with pytest.raises(ValueError):
        model.predict(jnp.ones((2, 5, 8)))

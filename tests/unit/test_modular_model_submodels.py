"""ModularCapibaraModel running Flax sub-models (requires JAX/Flax)."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")

import numpy as np  # noqa: E402

import core.modular_model as modular_model  # noqa: E402


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(modular_model, "TOML_AVAILABLE", False)
    monkeypatch.setattr(modular_model, "toml", None, raising=False)
    config = modular_model.ModularConfig()
    config.hidden_size = 16
    config.num_attention_heads = 2
    config.active_module_names = ["dual_process"]
    return modular_model.ModularCapibaraModel(config)


@pytest.fixture
def inputs():
    return jax.random.normal(jax.random.PRNGKey(3), (2, 5, 16))


def test_dual_process_is_loaded(model):
    assert list(model.module_names.values()) == ["dual_process"]
    assert model._is_flax_module(model.active_modules[0])


def test_forward_initialises_params_once(model, inputs):
    first = model(inputs)["outputs"]["module_0"]
    assert first["output"].shape == inputs.shape
    assert "dual_process" in model.module_params
    second = model(inputs)["outputs"]["module_0"]
    np.testing.assert_allclose(first["output"], second["output"])


def test_training_forward(model, inputs):
    out = model(inputs, training=True)["outputs"]["module_0"]
    assert out["output"].shape == inputs.shape


def test_metrics_are_recorded(model, inputs):
    metrics = model(inputs)["metrics"]
    assert "avg_steps" in metrics
    assert "compute_savings" in metrics


def test_load_module_weights(model, inputs, tmp_path):
    module = model.active_modules[0]
    trained = module.init(jax.random.PRNGKey(42), inputs)
    path = tmp_path / "dual_process.msgpack"
    module.save_model(path, trained)

    assert model.load_module_weights("dual_process", str(path)) is True
    out = model(inputs)["outputs"]["module_0"]["output"]
    np.testing.assert_allclose(out, module.apply(trained, inputs)["output"], atol=1e-5)

    assert model.load_module_weights("dual_process", str(tmp_path / "missing")) is False
    with pytest.raises(KeyError):
        model.load_module_weights("not_active", str(path))


def test_plain_modules_are_still_called_directly(model, inputs):
    calls = []

    class PlainModule:
        def __call__(self, x, training=False):
            calls.append(training)
            return {"output": x * 2}

    model.active_modules.append(PlainModule())
    out = model(inputs)["outputs"]
    np.testing.assert_allclose(out["module_1"]["output"], inputs * 2)
    assert calls == [False]
    with pytest.raises(TypeError):
        model.module_names[id(model.active_modules[1])] = "plain"
        model.load_module_weights("plain", "unused")

def test_incompatible_modules_are_reported_not_silently_loaded(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(modular_model, "TOML_AVAILABLE", False)
    monkeypatch.setattr(modular_model, "toml", None, raising=False)
    config = modular_model.ModularConfig()
    config.active_module_names = ["adaptive", "semiotic", "unknown"]

    with caplog.at_level(logging.WARNING):
        model = modular_model.ModularCapibaraModel(config)

    assert model.active_modules == []
    assert "AdaptiveSubmodel expects a dict of modality tensors" in caplog.text
    assert "MnemosyneSemioModule is an analysis component" in caplog.text
    assert "unknown" in caplog.text


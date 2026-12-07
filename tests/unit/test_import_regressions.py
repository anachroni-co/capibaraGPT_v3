"""Regression tests for modules that used to fail at import time.

Each module below was unimportable on main because of a wrong module path,
a missing symbol, a typo or an undefined name. They must import without the
optional accelerator stacks (JAX/Flax/Torch) installed.
"""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    # capibara.utils aliases the top-level utils package, so backends.py
    # had to live in utils/ to be importable as capibara.utils.backends.
    "capibara.utils.backends",
    "capibara.inference.kv_cache",
    "capibara.inference.speculative_decoding",
    "capibara.inference.watermarking",
    # TPUConfig was imported from a non-existent config.config module.
    "config.unified_model_config",
    "config.cot_config",
    # TpuOptimizedCache (capibara.utils.advance_cache) never existed.
    "modules.personality.cache_personality",
    # logger was used before being defined.
    "utils.ultra_utils_orchestrator",
    # Imported from the removed capibara.jax package.
    "capibara.jax_ext.tpu_v4.build",
    # Annotations / @jit evaluated at import time without JAX.
    "training.tpu.tpu_v6_consensus_optimizer",
    "training.tpu.tpu_v6e_trainer",
]


# Explicit ids: tests/conftest.py skips any test whose id contains "inference"
# when torch is missing, but none of these modules need torch.
@pytest.mark.parametrize(
    "module_name", MODULES, ids=[m.replace("inference", "infer") for m in MODULES]
)
def test_module_imports(module_name):
    importlib.import_module(module_name)


@pytest.mark.parametrize(
    "module_name",
    [
        # used sys and logging without importing them; IExperimentalModel not imported
        "sub_models.experimental.liquid",
        # used sys without importing it
        "sub_models.experimental.snns_LiCell",
        # 'fieldield' and 'unfreezeze' typos
        "sub_models.semiotic.semiotic_interaction",
        # imported AdvancedMemoryCacheModule and used TpuOptimizedCache (neither exists)
        "sub_models.experimental.dual_process",
    ],
)
def test_jax_modules_import_when_jax_is_available(module_name):
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    importlib.import_module(module_name)

"""
Modular Model - Core Implementation
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import os

try:
    import toml
    TOML_AVAILABLE = True
except ImportError:
    toml = None
    TOML_AVAILABLE = False

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax = None
    import numpy as jnp

try:
    from flax import linen as flax_nn
except ImportError:
    flax_nn = None
from capibara.core.memory_monitors import CoreIntegratedMemoryMonitor
from capibara.core.metrics import MetricsCollector
from capibara.core.module_registry import ModuleRegistry
from capibara.core.router import CoreIntegratedTokenRouter as Router
from capibara.interfaces.imodules import IModule

logger = logging.getLogger(__name__)


class ModularCapibaraError(Exception):
    """Base exception for modular model errors."""
    pass


class ModuleLoadingError(ModularCapibaraError):
    """Error when loading a module."""
    pass


class ModularConfig:
    """Configuration for ModularCapibaraModel."""

    def __init__(self):
        self._load_config()

    def _load_config(self):
        """Load configuration from TOML or use defaults."""
        config_root = Path(os.environ.get("CAPIBARA_CONFIG_ROOT", "capibara/config"))
        
        modular_config = {}
        dtypes_config = {"dtypes": {"model_dtype": "float32"}}
        
        if TOML_AVAILABLE:
            try:
                modular_config = toml.load(config_root / "configs_toml/production/modular_model.toml")
                dtypes_config = toml.load(config_root / "configs_toml/production/dtypes.toml")
            except Exception as e:
                logger.warning(f"Failed loading TOML config: {e}")

        # Model configuration
        model = modular_config.get("model", {})
        self.hidden_size: int = model.get("hidden_size", 768)
        self.vocab_size: int = model.get("vocab_size", 50257)
        self.max_context_length: int = model.get("max_context_length", 2048)
        self.num_router_experts: int = model.get("num_router_experts", 8)
        self.num_attention_heads: int = model.get("num_attention_heads", 12)
        
        # Data type
        dtype_str = dtypes_config.get("dtypes", {}).get("model_dtype", "float32")
        self.dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32

        # MoE configuration
        moe = modular_config.get("moe", {})
        self.enable_moe: bool = moe.get("enable_moe", False)
        self.moe_num_layers: int = moe.get("num_layers", 1)
        self.moe_num_experts: int = moe.get("num_experts", self.num_router_experts)
        self.moe_num_active_experts: int = moe.get("num_active_experts", min(4, self.moe_num_experts))
        self.moe_hidden_size: int = moe.get("hidden_size", self.hidden_size)

        # Active modules from config
        modules = modular_config.get("modules", {})
        self.active_module_names: List[str] = modules.get("active", [])


class ModularCapibaraModel:
    """Capibara model with modular capabilities."""
    
    def __init__(self, config: Optional[ModularConfig] = None):
        self.config = config or ModularConfig()
        
        # Core components
        self.registry: ModuleRegistry = ModuleRegistry()
        self.memory_monitor: CoreIntegratedMemoryMonitor = CoreIntegratedMemoryMonitor()
        self.metrics: MetricsCollector = MetricsCollector()
        
        # Router
        self.router: Router = Router(
            hidden_size=self.config.hidden_size,
            num_heads=self.config.num_attention_heads,
            dropout_rate=0.1,
            dtype=self.config.dtype,
        )

        # MoE system
        self.moe_layers: Dict[int, Any] = {}
        if self.config.enable_moe:
            self._init_moe()
        
        # Active modules. Flax sub-models are stateless: their parameters are
        # kept here, keyed by module name, and passed to ``module.apply``.
        self.active_modules: List[IModule] = []
        self.module_names: Dict[int, str] = {}
        self.module_params: Dict[str, Any] = {}
        self._rng = jax.random.PRNGKey(0) if jax is not None else None
        self._load_active_modules()

    def _init_moe(self):
        """Initialize MoE layers if available."""
        try:
            from capibara.core.moe import MoEConfig, create_moe_manager
            
            moe_config = MoEConfig(
                num_experts=self.config.moe_num_experts,
                num_active_experts=self.config.moe_num_active_experts,
                hidden_size=self.config.moe_hidden_size,
            )
            moe_manager = create_moe_manager(moe_config)
            
            for layer_id in range(self.config.moe_num_layers):
                self.moe_layers[layer_id] = moe_manager.create_layer(layer_id)
            
            logger.info(f"MoE initialized: {self.config.moe_num_layers} layers, {self.config.moe_num_experts} experts")
        except ImportError:
            logger.warning("MoE module not available")
        except Exception as e:
            logger.warning(f"MoE initialization failed: {e}")
        
    def _load_active_modules(self):
        """Load configured modules that satisfy the modular model's layer contract.

        The current forward path passes one tensor to each module. Experimental
        modules with a different input contract must not be registered as layers:
        doing so would defer a predictable incompatibility until the first
        forward pass.
        """
        factories = {}
        unavailable = {}

        try:
            from capibara.sub_models.experimental.dual_process import DualProcessThinkingFinal
        except Exception as exc:
            unavailable["dual_process"] = str(exc)
        else:
            factories["dual_process"] = lambda: DualProcessThinkingFinal(
                hidden_size=self.config.hidden_size
            )

        # These components are useful elsewhere in the project, but are not
        # callable tensor-to-tensor layers for this model's current forward path.
        incompatible = {
            "adaptive": (
                "AdaptiveSubmodel expects a dict of modality tensors and has "
                "additional configuration requirements; an adapter and dedicated "
                "forward contract are needed before it can be enabled here."
            ),
            "semiotic": (
                "MnemosyneSemioModule is an analysis component exposing "
                "process_features/analyze, not a callable model layer."
            ),
        }

        for name in self.config.active_module_names:
            if name in incompatible:
                logger.warning(
                    "Configured module '%s' was not loaded: %s",
                    name,
                    incompatible[name],
                )
                continue

            factory = factories.get(name)
            if factory is None:
                reason = unavailable.get(name, "no compatible module factory is registered")
                logger.warning("Configured module '%s' is unavailable: %s", name, reason)
                continue

            try:
                self.registry.register_factory(name, factory)
                module = self.registry.create_module(name)
                self.active_modules.append(module)
                self.module_names[id(module)] = name
                logger.info("Loaded module: %s", name)
            except Exception:
                logger.exception("Failed to load module %s", name)

    @staticmethod
    def _is_flax_module(module: Any) -> bool:
        return flax_nn is not None and isinstance(module, flax_nn.Module)

    def _get_module(self, name: str) -> Any:
        for module in self.active_modules:
            if self.module_names.get(id(module)) == name:
                return module
        raise KeyError(f"Module {name} is not active")

    def load_module_weights(self, name: str, path: str) -> bool:
        """Load trained weights for an active Flax sub-model.

        The sub-model must implement ``ISubModel.load_model``; returns False if
        loading fails. Without loaded weights a Flax sub-model is initialised
        with random weights on the first forward pass.
        """
        module = self._get_module(name)
        if not self._is_flax_module(module) or not hasattr(module, "load_model"):
            raise TypeError(f"Module {name} does not support loading weights")
        if not module.load_model(path):
            return False
        self.module_params[name] = module.loaded_params
        return True

    def _next_rng(self) -> Any:
        self._rng, key = jax.random.split(self._rng)
        return key

    def _run_module(self, module: Any, inputs: jnp.ndarray, training: bool) -> Any:
        """Call a sub-model: Flax modules through ``apply`` with their params."""
        if not self._is_flax_module(module):
            return module(inputs, training=training)

        name = self.module_names.get(id(module), module.__class__.__name__)
        params = self.module_params.get(name)
        if params is None:
            logger.warning(
                "Module %s has no loaded weights; initialising random weights "
                "(use load_module_weights to load trained ones)", name
            )
            params = module.init(self._next_rng(), inputs)
            self.module_params[name] = params
        rngs = {"dropout": self._next_rng()} if training else None
        return module.apply(params, inputs, training=training, rngs=rngs)

    @staticmethod
    def _scalar_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Turn 0-d arrays into floats so MetricsCollector records them."""
        result = {}
        for key, value in metrics.items():
            if getattr(value, "ndim", None) == 0:
                value = float(value)
            result[key] = value
        return result

    def __call__(
        self, 
        inputs: jnp.ndarray, 
        context: Optional[jnp.ndarray] = None,
        training: bool = False
    ) -> Dict[str, Any]:
        """Forward pass."""
        # Validate inputs
        inputs = self._validate_inputs(inputs)
        
        # Memory check
        if self.memory_monitor.should_cleanup():
            self.memory_monitor.force_cleanup()
        
        outputs: Dict[str, Any] = {}

        # MoE processing
        if self.moe_layers:
            moe_input = inputs
            for layer_id in sorted(self.moe_layers.keys()):
                try:
                    moe_result = self.moe_layers[layer_id](moe_input, training=training)
                    moe_input = moe_result.get("output", moe_input)
                    outputs[f"moe_{layer_id}"] = moe_result
                except Exception as e:
                    logger.error(f"MoE layer {layer_id} failed: {e}")
                    break
            inputs = moe_input
        
        # Module forward passes
        for i, module in enumerate(self.active_modules):
            try:
                module_output = self._run_module(module, inputs, training)
                outputs[f"module_{i}"] = module_output
                
                if isinstance(module_output, dict) and "metrics" in module_output:
                    self.metrics.update(self._scalar_metrics(module_output["metrics"]))
            except Exception as e:
                logger.error(f"Module {i} ({module.__class__.__name__}) failed: {e}")

        return {
            "outputs": outputs,
            "metrics": self.metrics.get_all(),
        }

    def _validate_inputs(self, inputs: Any) -> jnp.ndarray:
        """Validate and normalize inputs to proper tensor."""
        # Already a proper tensor
        if hasattr(inputs, 'shape') and len(inputs.shape) == 3:
            return inputs
        
        # Dict input - extract tensor
        if isinstance(inputs, dict):
            for key in ["hidden_states", "input_ids", "embeddings"]:
                if key in inputs and hasattr(inputs[key], 'shape'):
                    tensor = inputs[key]
                    if len(tensor.shape) == 3:
                        return tensor
                    if len(tensor.shape) == 2 and tensor.dtype in [jnp.int32, jnp.int64]:
                        # Token IDs - create dummy embeddings
                        batch_size, seq_len = tensor.shape
                        return jnp.ones((batch_size, seq_len, self.config.hidden_size), dtype=self.config.dtype)
        
        # Fallback
        logger.warning(f"Invalid input type {type(inputs)}, creating dummy tensor")
        return jnp.ones((1, 64, self.config.hidden_size), dtype=self.config.dtype)

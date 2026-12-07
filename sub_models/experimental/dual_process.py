"""Módulo de Pensamiento Dual Procesado - Versión Altamente Optimizada"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import jax
from jax import numpy as jnp #type: ignore
from flax import linen as nn #type: ignore
from flax import serialization #type: ignore
from interfaces.isub_models import ISubModel #type: ignore
from capibara.layers.smb_layer import SMBLayer, SMBLayerConfig

logger = logging.getLogger(__name__)


class DualProcessThinkingFinal(nn.Module, ISubModel):
    """Versión optimizada end with:
    - calculation correct de importancia
    - Uso eficiente de capas LayerNorm
    - Código limpio without importaciones innecesarias
    - setup precisa de dimensionalidad

    Flax modules are stateless, so the ISubModel methods keep the weights
    outside the module: ``load_model`` reads parameters written by
    ``save_model`` and ``predict`` runs inference with them.
    """

    hidden_size: int = 512
    max_system2_cycles: int = 6
    activation_threshold: float = 0.35
    num_system1_heads: int = 2
    num_system2_heads: int = 8
    dropout_rate: float = 0.1

    def setup(self):
        # System 1 - Componentes
        self.s1_attn = nn.MultiHeadDotProductAttention(
            num_heads=self.num_system1_heads,
            dropout_rate=self.dropout_rate
        )
        self.s1_norm = nn.LayerNorm()

        # System 2 - Componentes
        self.s2_attn = nn.MultiHeadDotProductAttention(
            num_heads=self.num_system2_heads,
            dropout_rate=self.dropout_rate
        )
        self.s2_mlp_in = nn.Dense(self.hidden_size * 4)
        self.s2_mlp_dropout = nn.Dropout(rate=self.dropout_rate)
        self.s2_mlp_out = nn.Dense(self.hidden_size)
        self.s2_norm1 = nn.LayerNorm()
        self.s2_norm2 = nn.LayerNorm()

        # Proyección de importancia
        self.importance_proj = nn.Dense(1)
        self.smb = SMBLayer(SMBLayerConfig(hidden_size=self.hidden_size, dropout_rate=self.dropout_rate))

    def __call__(
        self,
        x: jnp.ndarray,
        context: Optional[jnp.ndarray] = None,
        training: bool = False,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """Procesamiento dual with dimensionalidad corregida."""
        # System 1 - Procesamiento fast
        x = self.s1_norm(x + self.s1_attn(x, deterministic=not training))

        # Bloque feed-forward SMB
        x = self.smb(x, training=training)

        # calculation de importancia corregido
        importance = self._compute_importance(x)
        use_system2 = importance > self.activation_threshold

        # System 2 - Procesamiento condicional
        x, steps = self._process_conditionally(x, use_system2, training)

        return {
            "output": x,
            "metrics": self._collect_metrics(importance, use_system2, steps)
        }

    def _compute_importance(self, x: jnp.ndarray) -> jnp.ndarray:
        """calculation corregido de importancia."""
        pooled = jnp.mean(x, axis=1)  # (batch_size, hidden_size)
        importance = jax.nn.sigmoid(self.importance_proj(pooled))
        return importance.squeeze(-1)  # (batch_size,)

    def _system2_step(self, x: jnp.ndarray, training: bool) -> jnp.ndarray:
        """One System 2 refinement cycle (attention + MLP, post-norm)."""
        attn_out = self.s2_attn(x, deterministic=not training)
        x = self.s2_norm1(x + attn_out)
        hidden = nn.gelu(self.s2_mlp_in(x))
        hidden = self.s2_mlp_dropout(hidden, deterministic=not training)
        return self.s2_norm2(x + self.s2_mlp_out(hidden))

    def _process_conditionally(self, x: jnp.ndarray, mask: jnp.ndarray,
                               training: bool) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Apply ``max_system2_cycles`` System 2 cycles to the elements in ``mask``.

        Flax submodules cannot be called inside raw ``jax.lax.cond``/``scan``/
        ``vmap``, so the cycles run for the whole batch (sharing weights) and
        each element keeps either its refined or its original representation.
        """
        refined = x
        for _ in range(self.max_system2_cycles):
            refined = self._system2_step(refined, training)
        output = jnp.where(mask[:, None, None], refined, x)
        steps = jnp.where(mask, self.max_system2_cycles, 0).astype(jnp.int32)
        return output, steps

    def _collect_metrics(self, importance: jnp.ndarray,
                        use_system2: jnp.ndarray,
                        steps: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Métricas mejoradas."""
        return {
            "importance": importance,
            "system2_activated": use_system2.astype(jnp.float32),
            "system2_steps": steps.astype(jnp.float32),
            "compute_savings": 1 - jnp.mean(use_system2),
            "avg_steps": jnp.mean(steps),
            "max_importance": jnp.max(importance),
            "min_importance": jnp.min(importance)
        }

    def get_metrics(self) -> Dict[str, Any]:
        """Obtiene métricas del model."""
        return {
            "model_type": "dual_process_final",
            "hidden_size": self.hidden_size,
            "max_system2_cycles": self.max_system2_cycles,
            "activation_threshold": self.activation_threshold
        }

    def validate_input(self, x: jnp.ndarray) -> None:
        """Valida el format de input."""
        if x.ndim != 3:
            raise ValueError(f"La entrada debe ser 3D (batch, seq_len, dim), se obtuvo {x.ndim}D")
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"La dimensión de entrada debe ser {self.hidden_size}, se obtuvo {x.shape[-1]}")

    # ------------------------------------------------------------------
    # ISubModel interface
    # ------------------------------------------------------------------

    def get_config(self) -> Dict[str, Any]:
        """Configuration needed to rebuild this sub-model."""
        return {
            "model_type": "dual_process_final",
            "hidden_size": self.hidden_size,
            "max_system2_cycles": self.max_system2_cycles,
            "activation_threshold": self.activation_threshold,
            "num_system1_heads": self.num_system1_heads,
            "num_system2_heads": self.num_system2_heads,
            "dropout_rate": self.dropout_rate,
        }

    def init_params(self, rng: Optional[jax.Array] = None, seq_len: int = 1) -> Dict[str, Any]:
        """Initialise a fresh set of parameters for this configuration."""
        rng = jax.random.PRNGKey(0) if rng is None else rng
        dummy = jnp.zeros((1, seq_len, self.hidden_size), dtype=jnp.float32)
        return self.init(rng, dummy)

    def save_model(self, model_path: Union[str, Path], params: Dict[str, Any]) -> None:
        """Write ``params`` (as returned by ``init``/training) for ``load_model``."""
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(serialization.to_bytes(params))

    def load_model(self, model_path: str) -> bool:
        """Load parameters written by ``save_model``; keep them for ``predict``.

        Returns False (and logs why) if the file is missing or does not match
        this configuration.
        """
        try:
            data = Path(model_path).read_bytes()
            params = serialization.from_bytes(self.init_params(), data)
            # Check that the stored weights fit this configuration.
            jax.eval_shape(
                lambda p: self.apply(p, jnp.zeros((1, 1, self.hidden_size)))["output"], params
            )
        except Exception as exc:  # noqa: BLE001 - interface contract is a bool
            logger.error("Could not load dual-process weights from %s: %s", model_path, exc)
            return False
        # Flax modules are frozen dataclasses; the loaded weights are runtime
        # state of this instance, not part of the module definition.
        object.__setattr__(self, "_loaded_params", params)
        return True

    @property
    def loaded_params(self) -> Optional[Dict[str, Any]]:
        """Parameters loaded by ``load_model`` (None if nothing was loaded)."""
        return getattr(self, "_loaded_params", None)

    def predict(self, inputs: Any) -> Any:
        """Run inference with the weights from ``load_model``.

        Accepts ``(batch, seq_len, hidden_size)`` or ``(seq_len, hidden_size)``
        and returns the output representation with the same shape.
        """
        params = self.loaded_params
        if params is None:
            raise RuntimeError("No weights loaded: call load_model() before predict().")
        x = jnp.asarray(inputs, dtype=jnp.float32)
        unbatched = x.ndim == 2
        if unbatched:
            x = x[None]
        self.validate_input(x)
        output = self.apply(params, x, training=False)["output"]
        return output[0] if unbatched else output

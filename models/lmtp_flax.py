"""models/lmtp_flax.py

Capibara Slim — L-MTP Flax/JAX model (arXiv:2505.17505, NeurIPS 2025).

Provides a full Flax implementation of the backbone (SlimFlaxModel) and the
L-MTP look-backward prediction heads (LMTPHeads), plus a combined wrapper
(LMTPWrapper) ready for two-stage training and JIT-compiled inference.

Architecture recap
------------------
  SlimFlaxModel  — hybrid Transformer + Mamba backbone
    ├─ Embedding (vocab → hidden)
    ├─ blocks[0..N]
    │    ├─ FlaxTransformerBlock  (RMSNorm → RoPE-Attention → SwiGLU MLP)
    │    └─ FlaxMambaBlock        (conv1d → ZOH SSM via lax.scan → SiLU gate)
    ├─ RMSNorm
    └─ lm_head  (weight-tied to embedding)

  LMTPHeads — n_head linear heads; head i takes [h_prev; h_curr] → logits
    tokens_per_step = leap_k × (n_head − 1) + 1   (e.g. k=4,n=4 → 13)

  LMTPWrapper — SlimFlaxModel + LMTPHeads, exposes
    • __call__(input_ids) → (ntp_logits, lmtp_logits_list, hidden)
    • decode_step(tokens, h_prev) → (step_tokens, h_curr)

Usage
-----
    from models.lmtp_flax import LMTPConfig, LMTPWrapper, create_lmtp_model

    from config.model_config import HybridModelConfig
    cfg = LMTPConfig(backbone=HybridModelConfig(), n_head=4, leap_k=2)
    model = LMTPWrapper(cfg)

    # Initialise params
    import jax, jax.numpy as jnp
    key = jax.random.PRNGKey(0)
    dummy = jnp.ones((1, 16), dtype=jnp.int32)
    params = model.init(key, dummy)

Requires
--------
    pip install flax optax jax[cpu]    # CPU
    pip install jax[cuda12]            # GPU
    pip install jax[tpu]               # TPU / Axion
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Optional imports — every public symbol gets a no-op stub if unavailable
# ---------------------------------------------------------------------------

try:
    import jax
    import jax.numpy as jnp
    from jax import lax
    _JAX = True
except ImportError:
    _JAX = False

try:
    import flax.linen as nn
    _FLAX = True
except ImportError:
    _FLAX = False

_AVAILABLE = _JAX and _FLAX


def _require(name: str = "LMTPWrapper") -> None:
    if not _AVAILABLE:
        missing = []
        if not _JAX:
            missing.append("jax")
        if not _FLAX:
            missing.append("flax")
        raise ImportError(
            f"{name} requires JAX + Flax. Install with: "
            f"pip install {' '.join(missing)}"
        )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class LMTPConfig:
    """Combined config for backbone + L-MTP heads.

    Attributes:
        backbone:       Native HybridModelConfig for the transformer/mamba backbone.
        n_head:         Number of L-MTP prediction heads (≥ 1).
        leap_k:         Stride between consecutive head predictions.
                        tokens_per_step = leap_k × (n_head − 1) + 1.
        warmup_frac:    Fraction of total steps used for head-only warm-up.
        dtype:          Compute dtype (jnp.float32 / jnp.bfloat16).
    """
    # Import here to avoid circular at module level
    backbone: object = None          # Native or legacy compatible config
    n_head: int = 4
    leap_k: int = 2
    warmup_frac: float = 0.25
    dtype: str = "float32"           # "float32" | "bfloat16"

    def tokens_per_step(self) -> int:
        return self.leap_k * (self.n_head - 1) + 1


# ---------------------------------------------------------------------------
# Building blocks (Flax modules) — defined only when Flax is available
# ---------------------------------------------------------------------------

if _AVAILABLE:

    # ---- RMSNorm -----------------------------------------------------------

    class FlaxRMSNorm(nn.Module):
        dim: int
        eps: float = 1e-5
        dtype: jnp.dtype = jnp.float32

        @nn.compact
        def __call__(self, x):
            scale = self.param("scale", nn.initializers.ones, (self.dim,))
            xf = x.astype(jnp.float32)
            rms = jnp.sqrt(jnp.mean(xf ** 2, axis=-1, keepdims=True) + self.eps)
            return (scale * xf / rms).astype(self.dtype)

    # ---- Rotary Positional Embedding ----------------------------------------

    def _make_rope_freqs(dim: int, max_len: int, dtype) -> jnp.ndarray:
        inv_freq = 1.0 / (10000 ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
        t = jnp.arange(max_len, dtype=jnp.float32)
        freqs = jnp.outer(t, inv_freq)                       # (max_len, dim/2)
        emb = jnp.concatenate([freqs, freqs], axis=-1)       # (max_len, dim)
        return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)

    def _rotate_half(x):
        d = x.shape[-1] // 2
        return jnp.concatenate([-x[..., d:], x[..., :d]], axis=-1)

    def _apply_rope(q, k, cos, sin):
        # q, k: (B, H, L, D);  cos/sin: (L, D)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    # ---- Attention ---------------------------------------------------------

    class FlaxSlimAttention(nn.Module):
        hidden_size: int
        num_heads: int
        max_seq_len: int
        rms_norm_eps: float = 1e-5
        dropout_rate: float = 0.0
        dtype: jnp.dtype = jnp.float32
        num_kv_heads: Optional[int] = None

        @nn.compact
        def __call__(self, x, mask=None, deterministic: bool = True, *, cache=None, return_cache=False):
            B, L, _ = x.shape
            H = self.num_heads
            K = H if self.num_kv_heads is None else self.num_kv_heads
            if K <= 0 or H % K or self.hidden_size % H:
                raise ValueError('Invalid grouped attention dimensions')
            G = H // K
            D = self.hidden_size // H

            residual = x
            x = FlaxRMSNorm(self.hidden_size, self.rms_norm_eps, self.dtype)(x)

            q = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype)(x)
            k = nn.Dense(K * D, use_bias=False, dtype=self.dtype)(x)
            v = nn.Dense(K * D, use_bias=False, dtype=self.dtype)(x)

            # Reshape to (B, H, L, D)
            q = q.reshape(B, L, H, D).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, K, D).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, K, D).transpose(0, 2, 1, 3)

            cos, sin = _make_rope_freqs(D, self.max_seq_len, self.dtype)
            ring = cache is not None and len(cache) == 4
            fixed = cache is not None and len(cache) in (3, 4)
            offset = cache[2] if fixed else (0 if cache is None else cache[0].shape[2])
            if not fixed and offset + L > self.max_seq_len:
                raise ValueError('KV cache capacity exceeded')
            cos, sin = lax.dynamic_slice_in_dim(cos, offset, L), lax.dynamic_slice_in_dim(sin, offset, L)
            q, k = _apply_rope(q, k, cos, sin)

            if ring:
                if L != 1:
                    raise ValueError('Ring cache requires single-token steps')
                slot = offset % cache[0].shape[2]
                k = lax.dynamic_update_slice(cache[0], k.astype(cache[0].dtype), (0, 0, slot, 0))
                v = lax.dynamic_update_slice(cache[1], v.astype(cache[1].dtype), (0, 0, slot, 0))
            elif fixed:
                k = lax.dynamic_update_slice(cache[0], k.astype(cache[0].dtype), (0, 0, offset, 0))
                v = lax.dynamic_update_slice(cache[1], v.astype(cache[1].dtype), (0, 0, offset, 0))
            elif cache is not None:
                k = jnp.concatenate([cache[0], k], axis=2)
                v = jnp.concatenate([cache[1], v], axis=2)
            scale = D ** -0.5
            attn = jnp.einsum("bkgid,bkjd->bkgij", q.reshape(B,K,G,L,D).astype(jnp.float32), k.astype(jnp.float32)) * scale
            attn = attn.reshape(B,H,L,k.shape[2])

            causal = (jnp.arange(k.shape[2])[None, :] > (offset + jnp.arange(L))[:, None])[None, None]
            if ring:
                causal = (jnp.arange(k.shape[2]) > offset)[None, None, None, :]
            mask = causal if mask is None else (causal | mask.astype(bool))
            attn = jax.nn.softmax(jnp.where(mask, jnp.finfo(jnp.float32).min, attn), axis=-1)
            attn = jnp.where(mask, 0.0, attn).astype(v.dtype)
            if self.dropout_rate > 0 and not deterministic:
                attn = nn.Dropout(self.dropout_rate)(attn, deterministic=False)

            out = jnp.einsum("bkgij,bkjd->bkgid", attn.reshape(B,K,G,L,k.shape[2]), v).reshape(B,H,L,D)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, self.hidden_size)
            out = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype)(out)
            next_cache = (k, v, offset + L, cache[3]) if ring else ((k, v, offset + L) if fixed else (k, v))
            return (out + residual, next_cache) if return_cache else out + residual

    # ---- SwiGLU MLP --------------------------------------------------------

    class FlaxLatentAttention(nn.Module):
        """Experimental MLA-style attention with decoupled shared RoPE key."""
        hidden_size: int
        num_heads: int
        max_seq_len: int
        latent_rank: int
        rms_norm_eps: float = 1e-5
        dropout_rate: float = 0.0
        dtype: jnp.dtype = jnp.float32

        @nn.compact
        def __call__(self, x, mask=None, deterministic=True, *, cache=None, return_cache=False):
            B,L,_ = x.shape
            H = self.num_heads
            D = self.hidden_size // H
            R = self.latent_rank
            if R <= 0 or self.hidden_size % H or D % 2:
                raise ValueError("Invalid latent attention dimensions")
            residual = x
            x = FlaxRMSNorm(self.hidden_size,self.rms_norm_eps,self.dtype)(x)
            c = nn.Dense(R,use_bias=False,dtype=self.dtype,name="kv_down")(x)[:,None]
            c = FlaxRMSNorm(R,self.rms_norm_eps,self.dtype,name="latent_norm")(c)
            qr = nn.Dense(H*D,use_bias=False,dtype=self.dtype,name="q_rope")(x).reshape(B,L,H,D).transpose(0,2,1,3)
            kr = nn.Dense(D,use_bias=False,dtype=self.dtype,name="k_rope")(x)[:,None]
            q = nn.Dense(H*D,use_bias=False,dtype=self.dtype,name="q_content")(x).reshape(B,L,H,D).transpose(0,2,1,3)
            wk = self.param("key_up",nn.initializers.lecun_normal(),(R,H,D)).astype(self.dtype)
            wv = self.param("value_up",nn.initializers.lecun_normal(),(R,H,D)).astype(self.dtype)
            ring = cache is not None and len(cache)==4
            fixed = cache is not None and len(cache) in (3,4)
            offset = cache[2] if fixed else (0 if cache is None else cache[0].shape[2])
            if not fixed and offset+L > self.max_seq_len:
                raise ValueError("Latent cache capacity exceeded")
            cos,sin = _make_rope_freqs(D,self.max_seq_len,self.dtype)
            qr,kr = _apply_rope(qr,kr,lax.dynamic_slice_in_dim(cos,offset,L),lax.dynamic_slice_in_dim(sin,offset,L))
            if fixed:
                if ring and L != 1:
                    raise ValueError("Ring cache requires single-token steps")
                slot = offset % cache[0].shape[2] if ring else offset
                c = lax.dynamic_update_slice(cache[0],c.astype(cache[0].dtype),(0,0,slot,0))
                kr = lax.dynamic_update_slice(cache[1],kr.astype(cache[1].dtype),(0,0,slot,0))
            elif cache is not None:
                c = jnp.concatenate((cache[0],c),axis=2)
                kr = jnp.concatenate((cache[1],kr),axis=2)
            # Absorb key up-projection into queries; never expand cached keys/values.
            qc = jnp.einsum("bhid,rhd->bhir",q.astype(jnp.float32),wk.astype(jnp.float32))
            scores = (jnp.einsum("bhir,bjr->bhij",qc,c[:,0].astype(jnp.float32)) +
                      jnp.einsum("bhid,bjd->bhij",qr.astype(jnp.float32),kr[:,0].astype(jnp.float32))) * ((2*D)**-0.5)
            causal = (jnp.arange(c.shape[2])[None,:] > (offset+jnp.arange(L))[:,None])[None,None]
            if ring:
                causal = (jnp.arange(c.shape[2]) > offset)[None,None,None,:]
            mask = causal if mask is None else causal | mask.astype(bool)
            weights = jax.nn.softmax(jnp.where(mask,jnp.finfo(jnp.float32).min,scores),axis=-1)
            weights = jnp.where(mask,0.,weights)
            if self.dropout_rate > 0 and not deterministic:
                weights = nn.Dropout(self.dropout_rate)(weights,deterministic=False)
            z = jnp.einsum("bhij,bjr->bhir",weights,c[:,0].astype(jnp.float32))
            out = jnp.einsum("bhir,rhd->bhid",z,wv.astype(jnp.float32)).transpose(0,2,1,3).reshape(B,L,self.hidden_size)
            out = nn.Dense(self.hidden_size,use_bias=False,dtype=self.dtype,name="out")(out)
            nxt = (c,kr,offset+L,cache[3]) if ring else ((c,kr,offset+L) if fixed else (c,kr))
            return (out+residual,nxt) if return_cache else out+residual

    class FlaxSlimMLP(nn.Module):
        hidden_size: int
        intermediate_size: int
        rms_norm_eps: float = 1e-5
        dtype: jnp.dtype = jnp.float32

        @nn.compact
        def __call__(self, x):
            residual = x
            x = FlaxRMSNorm(self.hidden_size, self.rms_norm_eps, self.dtype)(x)
            gate = nn.Dense(self.intermediate_size, use_bias=False, dtype=self.dtype)(x)
            up   = nn.Dense(self.intermediate_size, use_bias=False, dtype=self.dtype)(x)
            x    = jax.nn.silu(gate) * up
            x    = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype)(x)
            return x + residual

    # ---- Transformer Block -------------------------------------------------

    class FlaxTransformerBlock(nn.Module):
        hidden_size: int
        num_heads: int
        intermediate_size: int
        max_seq_len: int
        rms_norm_eps: float = 1e-5
        dropout_rate: float = 0.0
        dtype: jnp.dtype = jnp.float32
        num_kv_heads: Optional[int] = None
        mla_rank: Optional[int] = None

        @nn.compact
        def __call__(self, x, mask=None, deterministic: bool = True, *, cache=None, return_cache=False):
            if self.mla_rank is not None:
                x = FlaxLatentAttention(self.hidden_size,self.num_heads,self.max_seq_len,self.mla_rank,
                    self.rms_norm_eps,self.dropout_rate,self.dtype)(x,mask=mask,deterministic=deterministic,cache=cache,return_cache=return_cache)
            else:
                x = FlaxSlimAttention(
                self.hidden_size, self.num_heads, self.max_seq_len,
                self.rms_norm_eps, self.dropout_rate, self.dtype,
                num_kv_heads=self.num_kv_heads,
            )(x, mask=mask, deterministic=deterministic, cache=cache, return_cache=return_cache)
            if return_cache:
                x, next_cache = x
            x = FlaxSlimMLP(
                self.hidden_size, self.intermediate_size,
                self.rms_norm_eps, self.dtype,
            )(x)
            return (x, next_cache) if return_cache else x

    # ---- Mamba Block (lax.scan SSM) ----------------------------------------

    class FlaxMambaBlock(nn.Module):
        """Selective SSM with FP32 recurrence and configurable scan.

        Preserves exponential A and approximate dt*B discretization.
        """
        hidden_size: int
        d_state: int = 16
        d_conv: int = 4
        expand: int = 2
        rms_norm_eps: float = 1e-5
        dtype: jnp.dtype = jnp.float32

        scan_mode: str = 'sequential'
        scan_chunk_size: int = 64

        @nn.compact
        def __call__(self, x, mask=None, deterministic: bool = True, *, reset=None, initial_state=None, return_state=False):
            B, L, d = x.shape
            d_inner = self.expand * self.hidden_size
            residual = x
            x = FlaxRMSNorm(self.hidden_size, self.rms_norm_eps, self.dtype)(x)

            # in_proj splits into x_part and z gate
            xz = nn.Dense(d_inner * 2, use_bias=False, dtype=self.dtype)(x)
            x_part, z = xz[..., :d_inner], xz[..., d_inner:]
            valid = jnp.ones((B, L), dtype=bool) if mask is None else mask.astype(bool)
            x_part = jnp.where(valid[..., None], x_part, 0)

            # Depthwise conv1d (causal)
            conv_w = self.param(
                "conv_w",
                nn.initializers.normal(0.02),
                (self.d_conv, 1, d_inner),
            )
            conv_b = self.param("conv_b", nn.initializers.zeros, (d_inner,))
            reset = jnp.zeros_like(valid) if reset is None else reset.astype(bool)
            history = (jnp.zeros((B, self.d_conv - 1, d_inner), dtype=x_part.dtype)
                       if initial_state is None else initial_state[1].astype(x_part.dtype))
            def conv_step(hist, values):
                u, m, r = values
                hist = jnp.where((m & r)[:, None, None], 0, hist)
                window = jnp.concatenate([hist, u[:, None, :]], axis=1)
                y = jnp.sum(window.astype(jnp.float32) * conv_w[:, 0, :], axis=1) + conv_b
                hist = jnp.where(m[:, None, None], window[:, 1:, :], hist)
                return hist, jnp.where(m[:, None], y, 0)
            history, x_conv = lax.scan(conv_step, history, (x_part.swapaxes(0, 1), valid.T, reset.T))
            x_conv = x_conv.swapaxes(0, 1)
            x_conv = jax.nn.silu(x_conv)

            # Input-dependent SSM params
            x_dbl = nn.Dense(
                self.d_state * 2 + 1, use_bias=False, dtype=self.dtype
            )(x_conv)
            dt_raw = x_dbl[..., :1]
            B_mat  = x_dbl[..., 1: 1 + self.d_state]
            C_mat  = x_dbl[..., 1 + self.d_state:]

            dt_proj = nn.Dense(d_inner, use_bias=True, dtype=self.dtype)
            dt = jax.nn.softplus(dt_proj(dt_raw))   # (B, L, d_inner)

            A_log = self.param(
                "A_log",
                lambda _, s: jnp.log(
                    jnp.arange(1, s[1] + 1, dtype=jnp.float32).reshape(1, -1).repeat(s[0], 0)
                ),
                (d_inner, self.d_state),
            )
            A = -jnp.exp(A_log.astype(jnp.float32))  # (d_inner, d_state)
            D_param = self.param("D", nn.initializers.ones, (d_inner,))

            from models.selective_scan import selective_scan
            y, final_state = selective_scan(dt, A, B_mat, C_mat, x_conv, valid,
                                  mode=self.scan_mode, chunk_size=self.scan_chunk_size,
                                  reset=reset, initial_state=None if initial_state is None else initial_state[0])
            y = y + x_conv * D_param
            y = y * jax.nn.silu(z)

            out = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype)(y)
            out = jnp.where(valid[..., None], out + residual, 0)
            return (out, (final_state, history)) if return_state else out

    # ---- SlimFlaxModel (backbone) ------------------------------------------

    class SlimFlaxModel(nn.Module):
        """CapibaraGPT-v3 backbone — hybrid Transformer + Mamba in Flax."""
        hidden_size: int
        num_layers: int
        num_heads: int
        intermediate_size: int
        vocab_size: int
        max_seq_len: int
        rms_norm_eps: float = 1e-5
        dropout: float = 0.0
        mamba_every_n: int = 0
        ssm_layers: Optional[Tuple[int, ...]] = None
        mamba_d_state: int = 16
        mamba_d_conv: int = 4
        mamba_expand: int = 2
        tie_embeddings: bool = True
        dtype: jnp.dtype = jnp.float32
        num_kv_heads: Optional[int] = None
        mla_rank: Optional[int] = None

        scan_mode: str = 'sequential'
        scan_chunk_size: int = 64

        @classmethod
        def from_config(cls, cfg, dtype=None):
            kw = dict(
                hidden_size=cfg.hidden_size,
                num_layers=cfg.num_layers,
                num_heads=cfg.num_heads,
                num_kv_heads=getattr(cfg, 'num_kv_heads', None),
                mla_rank=getattr(cfg, 'mla_rank', None),
                intermediate_size=getattr(cfg, 'intermediate_size', 4 * cfg.hidden_size),
                vocab_size=cfg.vocab_size,
                max_seq_len=getattr(cfg, 'max_seq_len', getattr(cfg, 'max_position_embeddings', 2048)),
                rms_norm_eps=getattr(cfg, 'rms_norm_eps', getattr(cfg, 'layer_norm_epsilon', 1e-5)),
                dropout=getattr(cfg, 'dropout', getattr(cfg, 'dropout_rate', 0.0)),
                mamba_every_n=getattr(cfg, 'mamba_every_n', 0),
                ssm_layers=tuple(cfg.ssm_layers) if getattr(cfg, 'ssm_layers', None) is not None else None,
                mamba_d_state=getattr(cfg, 'mamba_d_state', getattr(cfg, 'ssm_state_size', 16)),
                mamba_d_conv=getattr(cfg, 'mamba_d_conv', getattr(cfg, 'ssm_conv_kernel_size', 4)),
                mamba_expand=getattr(cfg, 'mamba_expand', 2),
                scan_mode=getattr(cfg, "scan_mode", "sequential"),
                scan_chunk_size=getattr(cfg, "scan_chunk_size", 64),
                tie_embeddings=getattr(cfg, 'tie_embeddings', False),
            )
            if dtype is not None:
                kw["dtype"] = dtype
            return cls(**kw)

        @classmethod
        def from_slim_config(cls, cfg, dtype=None):
            """Legacy API alias; no external dependency."""
            return cls.from_config(cfg, dtype=dtype)

        @nn.compact
        def __call__(
            self,
            input_ids,
            attention_mask=None,
            deterministic: bool = True,
            return_hidden: bool = False,
            document_reset=None,
            cache=None,
            return_cache=False,
        ):
            B, L = input_ids.shape

            if L > self.max_seq_len or self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
                raise ValueError('Invalid sequence length or RoPE head dimension')
            valid = jnp.ones((B, L), dtype=bool) if attention_mask is None else attention_mask.astype(bool)
            if valid.shape != (B, L):
                raise ValueError('attention_mask must have shape (batch, sequence)')
            streaming = cache is not None or return_cache
            if streaming and (attention_mask is not None or document_reset is not None or not deterministic):
                raise ValueError('Reference cache supports unpadded deterministic single-document inference only')
            if cache is not None and not return_cache:
                raise ValueError('Continuation requires return_cache=True')
            if cache is not None and len(cache) != self.num_layers:
                raise ValueError('Invalid cache layer count')
            next_cache = []
            # Causal mask
            mask = jnp.triu(jnp.ones((L, L), dtype=bool), k=1)  # (L, L)
            mask = mask[None, None, :, :]                          # (1, 1, L, L)
            if attention_mask is not None:
                # Also mask padding tokens
                pad = (attention_mask[:, None, None, :] == 0)
                mask = mask | pad

            reset = jnp.zeros_like(valid) if document_reset is None else document_reset.astype(bool)
            if reset.shape != valid.shape:
                raise ValueError('document_reset must match input shape')
            segments = jnp.cumsum(reset & valid, axis=1)
            mask = mask | (segments[:, None, :, None] != segments[:, None, None, :])
            embed = nn.Embed(self.vocab_size, self.hidden_size, dtype=self.dtype, name='embed')
            x = jnp.where(valid[..., None], embed(input_ids), 0)

            for i in range(self.num_layers):
                use_mamba = (i in self.ssm_layers if self.ssm_layers is not None else
                             self.mamba_every_n > 0 and i % self.mamba_every_n == 1 % self.mamba_every_n)
                if use_mamba:
                    x = FlaxMambaBlock(
                        self.hidden_size,
                        d_state=self.mamba_d_state,
                        d_conv=self.mamba_d_conv,
                        expand=self.mamba_expand,
                        rms_norm_eps=self.rms_norm_eps,
                        dtype=self.dtype,
                        scan_mode=self.scan_mode,
                        scan_chunk_size=self.scan_chunk_size,
                        name=f"mamba_{i}",
                    )(x, mask=valid, deterministic=deterministic, reset=reset,
                      initial_state=None if cache is None else cache[i], return_state=streaming)
                else:
                    x = FlaxTransformerBlock(
                        self.hidden_size,
                        self.num_heads,
                        self.intermediate_size,
                        self.max_seq_len,
                        self.rms_norm_eps,
                        self.dropout,
                        self.dtype,
                        num_kv_heads=self.num_kv_heads,
                        mla_rank=self.mla_rank,
                        name=f"transformer_{i}",
                    )(x, mask=None if streaming else mask, deterministic=deterministic,
                      cache=None if cache is None else cache[i], return_cache=streaming)
                if streaming:
                    x, layer_cache = x
                    next_cache.append(layer_cache)

            hidden = FlaxRMSNorm(
                self.hidden_size, self.rms_norm_eps, self.dtype, name="norm"
            )(x)

            hidden = jnp.where(valid[..., None], hidden, 0)
            logits = embed.attend(hidden) if self.tie_embeddings else nn.Dense(
                self.vocab_size, use_bias=False, dtype=self.dtype, name="lm_head"
            )(hidden)

            result = (logits, hidden) if return_hidden else logits
            return (result, tuple(next_cache)) if return_cache else result

    # ---- L-MTP Heads -------------------------------------------------------

    class LMTPHeads(nn.Module):
        """n_head linear heads for look-backward L-MTP.

        Each head i takes the concatenation [h_prev; h_curr] (2×hidden_size)
        and predicts token at offset (i+1)×leap_k ahead of the current position.
        """
        hidden_size: int
        vocab_size: int
        n_head: int = 4
        leap_k: int = 2
        dtype: jnp.dtype = jnp.float32

        def tokens_per_step(self) -> int:
            return self.leap_k * (self.n_head - 1) + 1

        @nn.compact
        def __call__(
            self,
            h_prev: jnp.ndarray,    # (B, T, hidden)
            h_curr: jnp.ndarray,    # (B, T, hidden)
        ) -> List[jnp.ndarray]:
            """Return list of n_head logit tensors, each (B, T, vocab)."""
            x = jnp.concatenate([h_prev, h_curr], axis=-1)   # (B, T, 2H)
            logits_list = []
            for i in range(self.n_head):
                logits_list.append(
                    nn.Dense(
                        self.vocab_size, use_bias=False, dtype=self.dtype,
                        name=f"head_{i}",
                    )(x)
                )
            return logits_list

    # ---- LMTPWrapper -------------------------------------------------------

    class LMTPWrapper(nn.Module):
        """Backbone + L-MTP heads — the combined model for training & inference.

        Forward pass returns:
            (ntp_logits, lmtp_logits_list, hidden_states)

        where:
            ntp_logits      (B, T, V)   — backbone next-token prediction
            lmtp_logits_list            — list of n_head (B, T, V) tensors
            hidden_states   (B, T, H)   — final backbone hidden states
        """
        cfg: LMTPConfig

        def setup(self):
            _require("LMTPWrapper")
            sc = self.cfg.backbone
            dtype = (jnp.bfloat16 if self.cfg.dtype == "bfloat16" else jnp.float32)
            self.backbone = SlimFlaxModel.from_config(sc, dtype=dtype)
            self.heads = LMTPHeads(
                hidden_size=sc.hidden_size,
                vocab_size=sc.vocab_size,
                n_head=self.cfg.n_head,
                leap_k=self.cfg.leap_k,
                dtype=dtype,
            )

        def __call__(
            self,
            input_ids,
            attention_mask=None,
            deterministic: bool = True,
        ):
            ntp_logits, hidden = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                deterministic=deterministic,
                return_hidden=True,
            )
            # look-backward: shift hidden right (zeros for first position)
            h_prev = jnp.concatenate(
                [jnp.zeros_like(hidden[:, :1, :]), hidden[:, :-1, :]],
                axis=1,
            )
            lmtp_logits = self.heads(h_prev, hidden)
            return ntp_logits, lmtp_logits, hidden

        def decode_step(
            self,
            token_ids: jnp.ndarray,   # (B, T) — full context so far
            h_prev: jnp.ndarray,      # (B, 1, H) — previous step hidden
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            """Single look-backward decode step.

            Returns:
                step_tokens  (B, tokens_per_step)  — greedy token candidates
                h_curr       (B, 1, H)             — hidden state at last pos
            """
            # Reference greedy decoding: auxiliary heads are not yet a verified
            # speculative decoder. Never fabricate missing intermediate tokens.
            tps = self.cfg.tokens_per_step()
            if token_ids.shape[1] + tps - 1 > self.backbone.max_seq_len:
                raise ValueError("Decode step exceeds context capacity")
            context = token_ids
            tokens = []
            for _ in range(tps):
                logits, hidden = self.backbone(context, deterministic=True, return_hidden=True)
                tok = logits[:, -1, :].argmax(-1, keepdims=True)
                tokens.append(tok)
                context = jnp.concatenate([context, tok], axis=1)
            return jnp.concatenate(tokens, axis=1), hidden[:, -1:, :]



else:
    # Stubs when JAX/Flax unavailable

    class FlaxRMSNorm:          # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("FlaxRMSNorm")

    class FlaxSlimAttention:    # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("FlaxSlimAttention")

    class FlaxMambaBlock:       # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("FlaxMambaBlock")

    class FlaxTransformerBlock: # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("FlaxTransformerBlock")

    class SlimFlaxModel:        # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("SlimFlaxModel")

    class LMTPHeads:            # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("LMTPHeads")

    class LMTPWrapper:          # type: ignore[no-redef]
        def __init__(self, *a, **kw): _require("LMTPWrapper")


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def create_lmtp_model(
    backbone_preset: str = "medium",
    n_head: int = 4,
    leap_k: int = 2,
    dtype: str = "bfloat16",
    *, backbone_config=None,
) -> "LMTPWrapper":
    """Create an LMTPWrapper from native configuration.

    Args:
        backbone_preset:  "small" | "medium" | "large"
        n_head:           Number of L-MTP prediction heads.
        leap_k:           Leap stride; tokens_per_step = leap_k*(n_head-1)+1.
        dtype:            "float32" | "bfloat16" (bfloat16 recommended for TPU).

    Returns:
        LMTPWrapper (Flax Module — call .init() to obtain parameters).
    """
    _require("create_lmtp_model")
    from config.model_config import HybridModelConfig, get_preset_config
    if backbone_config is None:
        if backbone_preset not in {"small", "medium", "large"}:
            raise ValueError("Use a native small/medium/large preset or explicit backbone_config; legacy size presets are unavailable")
        base = get_preset_config(backbone_preset)
        backbone_config = HybridModelConfig(**{k: v for k, v in vars(base).items()})
    cfg = LMTPConfig(
        backbone=backbone_config,
        n_head=n_head,
        leap_k=leap_k,
        dtype=dtype,
    )
    return LMTPWrapper(cfg)


__all__ = [
    "LMTPConfig",
    "LMTPWrapper",
    "LMTPHeads",
    "SlimFlaxModel",
    "FlaxTransformerBlock",
    "FlaxMambaBlock",
    "FlaxRMSNorm",
    "create_lmtp_model",
    "_AVAILABLE",
]

# Phase 1 — native SSM integration audit

Date: 2027-01-01. Audited immutable revision `aa4db8af7168d704b7d139ace9d151a23804ddde` (phase 0; production code from `ef6351ddde74144ca9e7955cb3a3f234d4b25439`). Research only; no production implementation, model training, hardware allocation or promotion.

## Decision

**GO for a bounded, opt-in phase 2 prototype using an explicitly hybrid tiny fixture. NO-GO for real checkpoint calibration or long-context performance claims** until the preset discrepancy, checkpoint provenance and numerical/backend baseline gates below are resolved. Phase 1 static audit and CPU subset completed; comprehensive baseline incomplete.

## Trace of actual entry points

| Path at audited revision | Finding |
|---|---|
| `scripts/train_jax_hpc.py:35-91` | Native JAX distributed trainer obtains get_preset_config(cfg.preset), rejects seq_len above max_position_embeddings, creates SlimFlaxModel.from_config, checks actual platform and device counts; metadata objective next_token_v1. Not automatically hybrid. |
| `training/hpc/jax_trainer.py:6-39` | Native next-token training on the supplied model; do not modify optimizer for post-training calibration. |
| `training/lmtp_flax_trainer.py:201-259` | Separate LMTP wrapper training route with warmup/head-only and full train steps. Calibration should operate on explicitly selected frozen backbone, not implicitly train these heads. |
| `scripts/train_lmtp_cpu.py:88-150` | ByteLM NumPy embedding/output training, not native selective SSM. Exclude from QMambaExtend comparisons. |
| `models/lmtp_flax.py:338-417,421-561` | FlaxMambaBlock -> SlimFlaxModel -> LMTPWrapper. Native SSM layer keys mamba_i; explicit ssm_layers or mamba_every_n selects schedule. |
| `models/hybrid_model.py` | Alternate model with learned position embeddings. Out of scope; cannot substitute for canonical path. |
| `models/quantized_runtime.py:23-100` | Packed CPU runtime creates QuantizedMamba / QuantizedTransformer per schedule. Token prefill loops over step. Context and state checks remain mandatory. |
| `models/litert_backbone.py:8-55` | FP32-only block export and manifest. It selects the same layer schedule and exports Mamba via export_mamba_block. Not proof of INT8 device-native execution. |

### P1-01 — preset discrepancy (blocking real training/calibration)

`config/model_config.py:17-98,153-193`: presets small/medium/large use ModelConfig; ultra uses UltraModelConfig; neuroadaptive uses NeuroAdaptiveConfig. None of these five presets supplies ssm_layers or mamba_every_n. `SlimFlaxModel.from_config` defaults to None/0 and its layer selector consequently chooses attention for all layers. HybridModelConfig does assign alternating layers but is not instantiated by the five preset entries. Verified by executing get_preset_config and applying the exact selector expression to each. This is a risk for the specific audited native HPC route, not a claim that every Capibara model lacks Mamba.

| Preset | Configured max context | Selected SSM layers |
|---|---:|---:|
| small | 512 | 0 |
| medium | 1024 | 0 |
| large | 2048 | 0 |
| ultra | 4096 | 0 |
| neuroadaptive | 1024 | 0 |

An explicit HybridModelConfig(num_layers=6) produces three SSM layer indices. Before real calibration, enumerate actual checkpoint parameter keys and validate model config, schedule and model identity; reject zero-SSM checkpoints. Do not silently reinterpret old presets or migrate Transformer-only checkpoints. Add explicit experimental hybrid fixture/preset in a later code change with regression coverage; do not change defaults.

## Numerical integration contract (P1-02)

Existing discretization is exp(dt*A) and approximate dt*B (not exact zero-order hold). For positive scale s after softplus use d'=float32(dt)*s for **both** terms: a=exp(d'*A), q=d'*B*x. State h'=a*h+q; readout C*h', then existing skip, gate, output projection and residual. Valid reset clears prior state before ingesting current token; invalid token holds state and convolution history. Smaller dt reduces decay but also input injection: longer retention is not inherently better; do not scale A or modify the skip path. Do not change discretization during this campaign.

- `models/lmtp_flax.py:395-411`: scale after softplus, before selective_scan; keep exact original path when disabled. Scalar per layer first, channel vector length hidden_size*mamba_expand next, stable layer identity mamba_i. Validate finite, positive factors before JIT; FP32 calculation, dtype behavior verified against BF16 baseline. Avoid data-dependent Python checks inside JIT and avoid putting calibration factors into checkpoint parameter tree.
- `models/selective_scan.py:7-72`: reference/sequential/associative/chunked share FP32 transition; no separate scaling within scan modes. `models/scan_dispatch.py:25-47` plans coefficient memory, not total peak; default Flax path calls selective_scan directly, not dispatch planner.
- `models/pallas_scan.py:7-70`: separate prototype, D divisible by 128 and N by 8; backward uses sequential reference replay, and normal Flax call does not select it. No assumption of TPU v6e native compilation or speedup.
- `models/cpu_scan.py:69-104`, `models/quantized_mamba.py:71-72`: same two-term recurrence; scale dt once at the block caller, never again in cpu_scan.
- `models/litert_mamba.py:46-52`: same recurrence in TF; export validated immutable scale constant or explicit separately versioned input. `models/litert_ssm.py` accepts dt directly; do not apply scale twice.
- Keep convolution histories and state in current precision. Quantization and precision reduction are separate axes.

Recommended profile contract: immutable validated sidecar with schema version, exact checkpoint digest/source revision, canonical model config/schedule digest, factor granularity and layer-indexed factors, target context, calibration provenance and deterministic profile digest. No profile means original weights and behavior. Unit scale must match baseline; profile fixed for whole stream and never switched with populated cache. Pass factors as explicit differentiable JAX arrays for phase 3; do not create a static module attribute for gradient calibration.

## Checkpoint and cache findings (P1-03)

- `training/hpc/jax_checkpoint.py:6-32` stores params, opt_state, step in Orbax plus exact metadata match on restore. Do not mutate resume metadata or source checkpoint for calibration; use read-only params and a distinct profile artifact. `training/lmtp_flax_trainer.py:359-387` has separate Orbax/pickle fallback; do not deserialize untrusted pickle.
- `models/quantized_checkpoint.py:16-99` is separate offline bundle, manifest v1 with per-file SHA256, source revision/config and precision. Quantized manifest is not a training resume checkpoint; bind sidecar to hash of the precise source bundle, not just repository revision.
- `models/weight_quantization.py:44-59` allows only Dense_0 and Dense_3 in Mamba, leaving Dense_1/2, A_log and other tensors FP32. INT4/INT8 only; existing group quantization does not replicate paper quantization of all eligible weights. Preserve actual per-tensor precision inventory when comparing.
- `models/quantized_runtime.py:52-55` defaults mamba_d_state=64 if config omits it, whereas `SlimFlaxModel:433,459` defaults to 16. Explicitly serialize required state size; reject missing/ambiguous values for experimental profiles rather than relying on these inconsistent defaults.
- `models/hybrid_cache.py:9-70,101-151` binds session/revision and model signature, but signature has no scale profile identity. Fixed-capacity cache and quantized runtime must enforce profile identity; changed profile requires a fresh cache. Tuple-based raw streaming cache lacks external identity and must not be used to switch profiles.
- No trained native 0.5B/3B/5B checkpoint was obtained or validated in this phase. Git tree/metadata are not evidence of trained language-model quality.

## Context and resource constraints (P1-04)

`models/lmtp_flax.py:185-207,257-260,488-513` creates RoPE bounds and a dense LxL causal/document mask; latter is created at model level even for a pure SSM schedule (compiler elimination is unverified). At L=65536 a single boolean LxL array is 4 GiB logically, and a single FP32 score matrix is 16 GiB before heads/batch; these are arithmetic sizes, not measured allocations. Attention GQA/MLA can change KV storage, not remove the dense score issue by itself. Scaled SSM does not solve these constraints. Compare identical attention configuration, separately evaluate RoPE extension/capacity/window controls; no silent truncation. Streaming is limited to deterministic unpadded single-document inference. `models/hybrid_cache.py` and CPU/LiteRT runtime enforce capacity/max_seq_len even with sliding cache. Do not advertise 64K support until real runs.

## Baseline evidence

Local snapshot of the exact source at audited revision, Python 3.12.16, NumPy 2.3.5, x86_64. JAX, Flax, pytest and TensorFlow absent. Invoked unchanged NumPy test bodies directly (excluded pytest import/decorators, explicitly expanded parameter combinations); not a pytest suite or CI run.

| Existing test body | Result |
|---|---|
| test_cpu_scan.py::test_cpu_streaming | PASS |
| test_quantized_mamba.py::test_mamba_packed (bits=4/8, k=1/4) | PASS 4/4 |
| test_quantized_mamba.py::test_scalar_recurrent_oracle | PASS |
| JAX / Flax, cross-backend numerical parity, gradients, TPU, actual ARM, LiteRT | NOT RUN |

Six CPU test cases passed including masks, resets, packed vs dequantized reference and independent scalar recurrence. Preset selector audit additionally reproduced the 0/5 hybrid presets finding. No PPL, retrieval, latency or memory measurements were collected.

Reproduce full baseline in a compatible environment (pinned versions match canonical-core and litert-export workflows):
```sh
git checkout aa4db8af7168d704b7d139ace9d151a23804ddde
python -m pip install 'jax[cpu]==0.4.38' flax==0.10.2 optax==0.2.4 pytest
JAX_PLATFORMS=cpu python -m pytest -o addopts='' tests/unit/test_scan_contract.py tests/unit/test_selective_scan.py tests/unit/test_cpu_scan.py tests/unit/test_scan_dispatch.py tests/unit/test_pallas_scan.py tests/unit/test_quantized_mamba.py tests/unit/test_quantized_runtime.py tests/unit/test_quantized_checkpoint.py -v
# Separate environment if needed; match existing .github/workflows/litert-export.yml:
python -m pip install tensorflow-cpu==2.18.0
python -m pytest -o addopts='' tests/unit/test_litert_ssm.py tests/unit/test_litert_mamba.py tests/unit/test_litert_backbone.py -v
```

Existing workflows are path-filtered: canonical-core triggers on applicable pull requests or push to its existing stabilization branch, not necessarily research-branch push; no CI success inferred from documentation-only commit.

## Phase 2 acceptance criteria

1. Explicit tiny hybrid fixture and nonempty SSM schedule, unchanged production preset semantics; profile validation rejects unknown/attention indices, incorrect shape, zero, negative, nonfinite scales, and source/config mismatch.
2. Identity (disabled and unit factors) parity for logits/state and unchanged parameter hashes; independent scalar oracle for nonunit scaling of transition and injection; all four JAX scan modes, FP32/BF16, CPU and prefill/decode parity within existing tolerance conventions.
3. Mask/reset, continuation, stale-cache rejection, gradients through scale, JIT compilation and non-regression for unmodified path. No profile mutation mid-session.
4. Full numerical baseline on CI using compatible dependencies; report failures/skips separately. Keep LiteRT parity, actual TPU and ARM benchmarks as later gates.
5. Freeze source weights; no change to default model behavior, no main merge, no cloud jobs. Real calibration is gated on a verified hybrid checkpoint and dataset split; long-context and quantization remain separate experiments.

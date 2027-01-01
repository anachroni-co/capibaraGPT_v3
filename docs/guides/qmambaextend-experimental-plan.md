# QMambaExtend — experimental research plan

Status: phase 0 (research plan; no implementation or performance claims).
Base: `ef6351ddde74144ca9e7955cb3a3f234d4b25439`.
Source: *QMambaExtend: Improving Long-Context Extension of Memory-Efficient Mamba Models*, supplied manuscript under ICLR 2025 review, sections 3–4 and appendix. Publication status not independently verified.

## Hypothesis and scope

Port post-training discretization calibration to CapibaraGPT's native hybrid SSM + attention stack. Keep checkpoint weights frozen; calibrate positive scalar or channel-wise scales, then apply dt_scaled = dt * scale after softplus and before both state transition and input discretization. Identity scale must preserve existing behavior. Quantization is an independent experimental axis. The paper reports 2K-to-64K extrapolation and up to 2.1x smaller weight footprint in its setting, not a guarantee of CapibaraGPT quality, end-to-end memory or throughput. It calibrates scales before inference, not dynamically per request. Training-time integration is a separate hypothesis.

## Initial code audit at base

- `models/lmtp_flax.py`: native FlaxMambaBlock computes positive dt using softplus around line 396 and invokes selective_scan around line 409. SlimFlaxModel combines Mamba and attention, and enforces max_seq_len around line 488; attention RoPE and cache capacity require independent evaluation. Verify actual training entry point and scans before changing signatures.
- `models/quantized_mamba.py`: CPU reference step computes dt with logaddexp then calls recurrent_step. Currently only selected projections accept packed weights; do not assume quantized dt projection.
- `models/litert_mamba.py`: TensorFlow/LiteRT reference step computes dt with softplus. Match the reference semantics and check conversion and actual device support.
- `models/weight_quantization.py`: existing packed format supports 4 and 8 bits, not 6. Start with INT8; INT6 needs explicit storage/kernel support and separate validation; INT4 is an exploratory control, not a paper replication.
- `models/hybrid_model.py`: alternative model has learned positional embeddings and explicit max_seq_length; do not silently extend its embedding table.
- `docs/guides/hybrid-state-cache.md`: bind cache to session and model revision; bind experimental scale profile as well. Never switch profiles mid-cache without recomputation.
- Existing unit tests for quantized Mamba and LiteRT Mamba provide regression entry points. Identify active training and inference routes in phase 1; do not duplicate implementations unnecessarily.

## Campaign

| Phase | Deliverable | Gate |
|---|---|---|
| 1 | Map canonical model, scans, checkpoint schema, attention limits, TPU/CPU dispatch and LiteRT export, with baseline fixtures | Reproducible baseline and known hardware constraints |
| 2 | Opt-in positive scaling, identity default; per-layer scalar then channel vector; JAX/CPU equivalence | Existing tests, identity parity, finite values, reset/mask and prefill/decode/cache consistency |
| 3 | Frozen-checkpoint calibration: zeroth-order SPSA for scalar scales and gradients for channel scales | Verify unchanged base weights by hash; separate calibration/validation/test data, logged seeds/config; stable calibration |
| 4 | Context extrapolation at 2K/4K/8K/16K/32K/64K where supported; attention/RoPE/cache controls | Compare matched context baseline, unscaled attention controls, held-out NLL/PPL, passkey at varied depths, multi-key retrieval and real long-document QA; report unsupported lengths explicitly |
| 5 | FP32/BF16 vs INT8, independently and combined with calibrated scales; INT6 only after actual format support | Quality and memory ablations, full process RSS/device peak plus packed-weight bytes, tokens/s and TTFT; check quantization overhead |
| 6 | TPU JAX/XLA and CPU ARM Axion; separate LiteRT mobile/edge conversion and execution | Real-device results, no fallback misreported as native execution; report compiler and hardware versions |
| 7 | Optional training-time experiment (learned scale/long-context curriculum) with matched training cost; compare against post-training route | No claim of original paper reproduction for this extension |
| 8 | Register candidate profile/checkpoint in Evolution Engine with lineage, reproducible evaluation and Pareto comparison | Explicit review; no automatic promotion or merge |

Model targets: start tiny for invariants, then available frozen checkpoints around 0.5B (edge), 3B (mobile), 5B (laptop). TPU target is Google Cloud v6e-64 subject to actual allocation and compatible runtime; no job submission or spend in phase 0. Report hardware/backend, model SHA, tokenizer, profile SHA, context length, seed, calibrator and dataset split. Keep profiling of attention's quadratic prefill and cache growth separate from SSM recurrence.

## Safety and decision criteria

Experimental branch only; no main changes or automatic merge. Existing paths remain default. Do not claim 64K support from a synthetic scan alone. Report short-context regressions, long-context quality, peak memory and latency together, with repeated runs and uncertainty. Set quantitative promotion thresholds against measured baseline before examining held-out results; if no suitable trained checkpoint exists, report that as a blocker rather than treating random weights as language quality evidence. Validate real LiteRT operators and device memory, not just conversion success.

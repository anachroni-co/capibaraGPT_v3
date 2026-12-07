# Canonical core deep static audit
Baseline 809bb897959d888cfc69bd3c119fb845da61ce97. No runtime tests executed. Scope: models/lmtp_flax.py, training/lmtp_flax_trainer.py, training/data_loader.py, scripts/launch_axion_training.py (excerpt), models/__init__.py, pyproject.toml, .github/workflows/python-app.yml. Exact fetches of models/architecture.py, models/architecture/__init__.py, models/slim_200m.py and tests/unit/test_lmtp_flax.py returned 404; alternate locations not ruled out.
## P0 blockers
- Factory and from_slim_config import models.architecture.SlimConfig; Axion script imports models.slim_200m. Restore or redirect only after historical source inventory; test clean checkout imports and smoke init.
- FlaxMambaBlock: conv inputs may differ in dtype (BF16 projection vs FP32 kernel); scan init BF16 vs FP32 recurrence. Test BF16 init/forward/backward, explicit FP32 state and compatible conv types.
- Warmup zeros backbone gradients but AdamW still applies decoupled weight decay. Freeze updates with optimizer partition/set_to_zero; assert exact unchanged backbone and changed heads.
- LMTPWrapper.decode_step ignores NTP logits, predicts sparse offsets and fills gaps by repeating tokens; no acceptance verification. Disable as final generation path until verified decoding; compare greedy baseline, offset alignment and EOS.
## P1 correctness
- SlimFlaxModel tie_embeddings flag unused in forward; separate lm_head Dense. Verify external tying or implement explicit tied projection with migration.
- mamba_every_n=1 selects no Mamba layers (i % n == 1); explicit layer schedule, preserve legacy checkpoint layout.
- Mamba ignores attention_mask; conv and recurrent state need padding/segment reset semantics. Transformer masks keys only; all-masked rows softmax finite minimum to uniform. Test packed vs independent and left/right padding.
- Trainer never forwards attention_mask; loss uses same mask for all offsets, clips invalid IDs silently. Require target-specific validity and segment boundaries; fail on invalid vocabulary IDs.
- Fixed dropout PRNGKey(0) every step; fold in step/process/device and checkpoint RNG.
- ShardDataLoader yields dict input_ids/labels, trainer expects extended tuple; explicit adapter or unified contract. drop_last=False duplicates last example without mask; pad_id unused; infinite loop if no valid batches; no process partition or resumable cursor. Test exact token accounting and empty/corrupt shards.
- Checkpoint helpers save whole state, load annotation promises params; pickle fallback unsafe for untrusted input and may fail serializing static functions. Define versioned weights/resume contracts, atomic writes, restore template and cursor.
- eval_interval and warmup_frac unused in inspected trainer; stage 2 resets optimizer and step; document phase semantics and implement validation.
## P2 scalability
- Attention materializes B,H,L,L; Mamba materializes dA and dB B,L,d_inner,d_state. Example B=1,L=32768,d_inner=4096,N=16: each FP32 tensor 8 GiB before compiler optimization. Profile XLA, chunked scan and efficient attention; do not claim measured peak.
- dB=dt*B is approximation, not exact ZOH (exp(dt*A)-1)/A*B. Preserve baseline and compare exact stable expm1 variant, not silent change.
- No persistent recurrent state/KV interface in inspected backbone; decode recomputes full prefix. Define prefill/decode/reset and parity tests.
- LMTP heads each project 2H to V; count actual parameters and logits memory, test shared/low-rank alternatives.
- pyproject GPU extra is PyTorch; JAX GPU environment needs pinned separate extra/container; CPU Axion not TPU. Existing CI coverage gates exclude models and no explicit Flax numerical gate in inspected workflow. Add dedicated CPU JAX tests and accelerator smoke jobs.
## Acceptance order
1. Resolve missing imports and establish tiny FP32/BF16 forward/backward.
2. Freeze semantics, causal/segment masks, target alignment, decode correctness.
3. Checkpoint and data contract, reproducibility.
4. Profile memory and implement streaming state.
5. Only then Mamba-2/3, GQA/MLA and scaling experiments.
BACKLOG.md remains engineering source of truth; findings need verified issue entries before implementation. No runtime changes in this PR.
# Preliminary integration audit
Date 2026-12-07. Source excerpts read from main: README.md, BACKLOG.md, training/README.md, models/lmtp_flax.py, training/lmtp_flax_trainer.py, core/backends/__init__.py, docs/guides/marenostrum5-training.md. Not a complete tree audit; no tests executed.
- EXTEND models/lmtp_flax.py: hybrid backbone and L-MTP; inspected attention projects Q/K/V to equal hidden size and uses explicit attention einsum; GQA/MLA not established here. Preserve reference before replacing.
- EXTEND training/lmtp_flax_trainer.py: head warmup then joint tuning, AdamW and masked losses; audit offset targets and freeze semantics before CETA.
- KEEP training/README.md production/research boundary; no production imports of training.research.
- EXTEND data loader/preprocessing/capture as documented; audit privacy and licenses.
- KEEP core/backends registry; current GPU interface describes PyTorch, while HPC guide mandates JAX GPU training. Resolve contract without removing existing backend.
- EXTEND training/hpc and existing MN5 guide; ISSUE-009–013 are blockers. Do not create parallel HPC stack.
- VERIFY existing model soup, distillation, LoRA, MoE, quantization and GGUF implementations cited in README/BACKLOG; exact source inventory pending.
- VERIFY relationship of SlimFlaxModel naming to independent capibara-slim repo; no cross-repo merge or dependency change.
- NEW only after inventory: scientific experiment registry, checkpoint DAG metadata, Mamba-3 and CAMA candidates if absent.
- Existing ISSUE-001 semantic embedding fallback, ISSUE-006 coverage, ISSUE-007 TOON evaluation and ISSUE-008 stale imports remain open.
Next: pin main SHA, enumerate model/config/checkpoint/training paths, run baseline tests, then map symbols and acceptance criteria. No code change in this documentation branch.
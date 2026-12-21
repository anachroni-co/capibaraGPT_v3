# Backlog - Pending Technical Work

Last updated: `2026-12-21` (verified against `main` at `7cd92a6`)

This is the single source of truth for pending technical work in CapibaraGPT v3.
The previous auto-generated files (`TODOs.md`, `TODOs_PRIORITIZED.md` and 20 per-folder `TODOs.md`) were removed because they were low-signal regex scrapes of code comments: the vast majority of their ~796 "pending" items were false positives (e.g. comments containing the word "Simulate", lines inside example code in READMEs, or meta-references to the TODO files themselves).

All items below have a concrete scope, a clearly stated problem, and verifiable exit criteria. New items should follow the same format.

---

## ISSUE-001 — `training`: remove remaining TPU consensus mocks

**Labels:** `training`, `consensus`, `tpu`, `high-priority`

**Scope**

- `training/tpu/tpu_v6_consensus_optimizer.py`

**Problem**

With the default `TPUv6ConsensusConfig`, `query_embedder` and `expert_embedder` are `None`, so query and expert embeddings fall back to `_deterministic_embedding`: a SHA256 fingerprint of the text/expert name that is explicitly **not** a semantic embedding. Expert ranking in the default path is therefore still based on arbitrary fingerprints.

**Progress** (2026-04-22, PR #124, `6a77c3f`)

- Random PRNG mock embeddings replaced by deterministic SHA256 fingerprints; `query_embedder` / `expert_embedder` hooks added to inject a real model.
- Performance metrics derived from real execution; CPU fallback kept.
- Integration test: `tests/integration/test_tpu_v6_consensus_optimizer.py`.
- Since 2026-07 the optimizer imports from `training.research.consensus` (`285200f`).

**Exit criteria**

- [ ] Real embeddings in the main flow: a real embedding model wired by default (or the fingerprint fallback disabled / made an explicit error outside tests).
- [x] Performance metrics based on real execution.
- [x] A documented minimal integration test.

---

## ISSUE-006 — `tests`: expand coverage for `core` and `training`

**Labels:** `tests`, `maintenance`, `medium-priority`

**Scope**

- `tests/unit/`, `tests/integration/`

**Problem**

Coverage ratio is roughly one test file per 3,800 LOC and ~0.85 test functions per production module. `core/backends`, `core/routers` and `core/cot` are still below the 70% target.

**Progress** (2026-07-01)

- CI coverage gates are live in `.github/workflows/python-app.yml`: `core/routers` + `core/cot` at 55% (`--cov-fail-under=55`) and `core/backends` at 40%.
- New `tests/unit/test_backends_utils.py` (hardware detection, device info, registry) — commit `04b3f3c`.
- Consensus integration tests added: `test_training_consensus_surface.py`, `test_meta_consensus_no_mocks.py`, `test_federated_consensus_smoke.py`. Since the 2026-07 refactor they target `training/research/consensus` (commit `3b04029`).
- `core/cot/enhanced_cot_module.py` now splits the CPU direct-call implementation from the Flax variant (`a60ba96`) and `core/routers/base.py` no longer inherits from `flax.linen.Module` (`bf4edde`). Both changes make the previously JAX-only lines reachable on CPU, so the numbers below need re-measuring.

**Progress** (2026-05-04)

Added 25 new unit tests across `test_routers_bto.py` and `test_cot_module.py` (total now 548 pass):

| Area | Before | After | Notes |
|---|---|---|---|
| `core/cot/__init__.py` | 67% | 100% | ChainOfThought, create_cot_handler |
| `core/cot/factory.py` | 33% | 100% | All three factory functions |
| `core/cot/module.py` | 85% | 87% | Pre-initialized call path |
| `core/cot/enhanced_cot_module.py` | 57% | 58% | Loop completion branch |
| `core/routers/base.py` | 35% | 69% | setup(), matmul, fallback, recovery, metrics |
| **core/cot (combined)** | ~60% | **68%** | 2% gap is JAX-specific paths (need hardware) |
| **core/routers (combined)** | ~65% | **76%** | ✓ above 70% |

**Remaining gaps**

- `core/cot` at 68% (not yet 70%) as of 2026-05-04; re-measure after the CPU/Flax split (`a60ba96`).
- `core/backends`: ~60% overall; `gpu_backend.py` (28%) and `tpu_backend.py` (27%) require GPU/TPU hardware.
- CI gates are below target (55% / 40% instead of 70%).

**Exit criteria**

- [ ] At least 70% coverage in `core/backends`, `core/routers`, `core/cot`.
- [x] Integration tests covering the main path of the consensus code (now `training/research/consensus`).
- [x] CI gate on a minimum coverage threshold.
- [ ] CI gates raised to 70% once the coverage above is reached.

---

## ISSUE-007 — `core/special_tokens`: validate TOON context parsing on 3B base model

**Labels:** `inference`, `toon`, `fine-tuning`, `quality`

**Scope**

- `core/special_tokens/search.py` — `SearchTokenHandler(use_toon=True)`
- `core/special_tokens/web_search.py` — `WebSearchHandler(use_toon=True)`
- Fine-tuning pipeline that prepares training data for the 3B model

**Problem**

TOON tabular format reduces RAG/web-search prompt tokens by ~30–40%, but
a 3B base model trained before TOON existed (pre-Nov 2025) has not seen
this format during pretraining. When context is dense (many results, long
snippets), the model may misparse tabular rows or ignore them, degrading
response quality. The `use_toon=False` fallback exists but has not been
empirically evaluated on the target model.

**Exit criteria**

- Benchmark: compare accuracy with `use_toon=True` vs `False` on a
  held-out RAG-dependent eval set (min 200 examples).
- If accuracy drops >2 points: add TOON-formatted examples to fine-tuning
  data via `training/data_capture` pipeline and re-evaluate after one
  fine-tuning run.
- If accuracy is equivalent or better: document as validated in this entry.
- Once validated, confirm `use_toon=True` as default or flip to `False`
  and defer TOON fine-tuning to a later milestone.

---

## ISSUE-008 — cleanup: leftovers after the 2026-07 pruning

**Labels:** `maintenance`, `cleanup`, `low-priority`

**Scope**

- `capibara/__init__.py`
- `services/automation/agent_executor.py`, `services/automation/n8n_service.py`
- `training/research/README.md`

**Problem**

The 2026-07 pruning (46 files/directories deleted across `core/`, `capibara/` and `training/`) left stale references behind:

- `capibara/__init__.py` still tries `from . import routers` / `from . import optimizations`; both packages were deleted (`e677e60`, `0c19f9c`), so these blocks always fall into the `except` branch.
- `agent_executor.py` still labels the standard path as `# Use standard n8n execution (simulated)` and the `n8n_service.py` module docstring still says "Some execution paths are simulated", although ISSUE-003 removed the simulation.
- `training/research/README.md` still lists "Mocks pendientes: BACKLOG ISSUE-001/002" for `consensus/`; ISSUE-002 is resolved and ISSUE-001 now only concerns `training/tpu/` (real embeddings), not `consensus/`.

**Exit criteria**

- [ ] Remove the dead `routers` / `optimizations` import blocks (and their `*_AVAILABLE` flags, after checking no caller reads them).
- [ ] Update the outdated comments/docstrings in `services/automation`.
- [ ] Update the `consensus/` row in `training/research/README.md`.
- [ ] Full `pytest tests/` run passes after the pruning (no imports of deleted modules).

---

## ISSUE-010 — `training`: JAX multi-node GPU training loop for MareNostrum 5

**Labels:** `training`, `hpc`, `marenostrum5`, `jax`, `high-priority`

**Scope**

- `scripts/train_jax_hpc.py` (native JAX entry point), `training/hpc/jax_distributed.py`, `training/hpc/jax_trainer.py`, `training/hpc/jax_checkpoint.py`
- Tests: `tests/unit/test_hpc_jax_training.py`; CI: `.github/workflows/hpc.yml`; guides: `docs/guides/hpc-jax-runtime.md`, `docs/guides/hpc-jax-experiments.md`

**Problem**

The model is JAX/Flax and the legacy HPC layer (`scripts/train_eurohpc.py`, DeepSpeed/FSDP) is PyTorch-only. Decision (2026-12-07): train in JAX on the H100 nodes; do not port the model to PyTorch. A native JAX entry point now exists, but it is data-parallel only and has not run on GPUs.

**Progress** (2026-12, PR #159, #164)

- `scripts/train_jax_hpc.py` initialises `jax.distributed` from SLURM, builds a global data-parallel `Mesh`, shards `.npy` token shards per process, supports bf16 and gradient accumulation, logs from process 0 and records runtime provenance.
- Orbax full-state checkpoints with `CAPIBARA_RESUME=1` restricted to matching dataset/config/topology.
- `scripts/hpc_jax_smoke.py`: collective smoke test, run in CI on CPU with 2 simulated host devices.

**Exit criteria**

- [x] `jax.distributed.initialize()` under SLURM; global `Mesh` over all GPUs with data parallelism.
- [ ] Parameter/optimizer-state sharding (`NamedSharding`); today parameters and optimizer state are replicated, so large presets may not fit in device memory.
- [x] Data loader shards `.npy` shards per process; bf16; gradient accumulation.
- [ ] Auxiliary L-MTP heads trained (the entry point uses next-token loss only); LR schedule confirmed.
- [x] Orbax checkpoints with resume from the latest committed checkpoint; logging only from process 0.
- [ ] Exact numerical continuation after resume, interrupted-checkpoint recovery and multi-host Orbax restore validated.
- [x] Runs on CPU with several simulated devices in a test/CI job.

---

## ISSUE-011 — `scripts/slurm`: MareNostrum 5 job script and verified system specs

**Labels:** `hpc`, `marenostrum5`, `infra`, `medium-priority`

**Scope**

- `scripts/slurm/train_marenostrum5.sh`, `training/hpc/eurohpc_config.py` (`EuroHPCSystem.MARENOSTRUM5`), `training/hpc/providers/marenostrum5.py`
- Guides: `docs/guides/training-bsc-workshop.md`, `docs/guides/training-marenostrum-discovery.md`

**Problem**

The MN5 job template now exists, but the system description in code is still unverified: `SystemSpecs` keep 80 GB per GPU (MN5 accelerated nodes are believed to have 64 GB H100) and module names (`cuda/12.2`, `cudnn/9.0`, `nccl/2.19`, `python/3.11`) that have not been checked on the system. The BSC workshop (2026-12-15) gave login/transfer endpoints but the GPU QoS in the invitation differs from the slides.

**Progress** (2026-12)

- `scripts/slurm/train_marenostrum5.sh`: one task per node with `srun`, absolute `CAPIBARA_REPO/CONFIG/PYTHON`, offline flags, optional resume; account/partition/QoS/walltime are supplied explicitly at `sbatch` time.
- Optional Slurm reservations and a dedicated transfer SSH alias (PR #166); read-only discovery of SLURM associations and remote software modules from the Training Studio.

**Exit criteria**

- [ ] Specs (GPU memory, CPUs per node, modules or container, NCCL/IB settings) verified against the BSC MareNostrum 5 user guide and corrected in `eurohpc_config.py`.
- [x] SLURM script with account/partition/QoS supplied at submission, `srun` launch for the JAX loop.
- [ ] Actual account, partition, QoS and GPFS paths confirmed with BSC for the current allocation.
- [ ] Hostname auto-detection confirmed on an MN5 login node.

---

## ISSUE-012 — `hpc`: offline environment for MareNostrum 5 jobs

**Labels:** `hpc`, `marenostrum5`, `infra`, `medium-priority`

**Scope**

- `services/training/runtime_wheelhouse.py`, `services/training/runtime_transfer.py` (runtime and code staging), `scripts/slurm/train_marenostrum5.sh`
- Container definition (Apptainer/Singularity), if adopted

**Problem**

MareNostrum 5 compute nodes have no internet access and no Docker. Code, a compatible offline JAX environment and data must be pre-staged. The control plane can now prepare a wheelhouse and transfer runtime/code with verified inventories, but no environment has been staged or run on MN5, and there is still no container image (BSC recommends Singularity `--nv`; the current runner expects an executable Python path).

**Exit criteria**

- [ ] Offline JAX/CUDA environment (wheelhouse or Apptainer image) with pinned versions, built outside MN5, provenance and ABI reviewed, documented.
- [ ] Data shards, tokenizer, code and initial weights staged onto GPFS from a transfer node with SHA-verified inventories (validation gate V06 in `docs/guides/training-studio-handoff.md`).
- [x] Job script exports `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `WANDB_MODE=offline`.
- [ ] Confirmed on a compute node that no code path downloads at runtime.

---

## ISSUE-013 — `hpc`: validation runs on MareNostrum 5 before a large allocation

**Labels:** `hpc`, `marenostrum5`, `validation`, `medium-priority`

**Scope**

- Job scripts from ISSUE-011; results recorded in `docs/guides/marenostrum5-training.md` and in the validation log of `docs/guides/training-studio-handoff.md` (gates V05, V07, V08)

**Problem**

The current version has not run on MareNostrum 5. During the BSC workshop (2026-12-15) a manual GPU job, an isolated JAX smoke test and a manual code transfer were done, but they are background evidence, not tests of the current code, and the workshop reservation has expired. Scaling efficiency, throughput and checkpoint/resume behaviour are unknown, so the size of the allocation to request cannot be justified. No automatic GPU dispatch is allowed: every job needs explicit operator authorization and a confirmed budget.

**Exit criteria**

- [ ] Smoke run: 1 node on the debug QoS completes N steps and writes a checkpoint.
- [ ] Scaling runs on 2 and 4 nodes with tokens/s per GPU recorded.
- [ ] A killed job resumes from its last checkpoint with identical loss curve continuation.
- [ ] Results and the resulting allocation estimate written to the guide.

---

## ISSUE-014 — `training-studio`: operational validation of the Linux candidate

**Labels:** `training-studio`, `release`, `validation`, `high-priority`

**Scope**

- `apps/training_studio/` (Phoenix LiveView), `apps/training_studio_desktop/` (Tauri), `services/training/` (FastAPI control plane)
- Plan and log: `docs/guides/training-studio-handoff.md` (gates V01–V10)

**Problem**

CI on `main@27c491b` is green (7/7 workflows; safety mutations 26/26; Evolution mutations 60/60), but that is CPU/simulated evidence only. The `.deb` candidate (`capibara-training-studio_0.1.0_amd64.deb`, CI run 49759033648) has not been installed and tested by an operator, and its CI artifact expires on **2026-12-23 09:04 UTC**. Development is frozen until the acceptance findings are reviewed.

**Exit criteria**

- [ ] V01: candidate downloaded and frozen before expiry (or rebuilt from the same SHA with new hashes recorded).
- [ ] V02–V04: install/upgrade on Ubuntu 24.04 amd64 (WSL2), native UI (Tauri + browser fallback, LiveView, Secret Service), local CPU pipeline and UNCERTAIN recovery — each PASS/FAIL/BLOCKED with evidence.
- [ ] V05–V08: MN5 read-only preflight, controlled staging, authorized one-GPU smoke, small CapibaraGPT run with Orbax restore (overlaps ISSUE-011…013).
- [ ] V09–V10: Evolution Engine on real evidence; acceptance and rollback review. Release 0.1.0 decided in a separate review.

---

## ISSUE-015 — `training-studio`: Linux packaging blockers before a release

**Labels:** `training-studio`, `packaging`, `release`, `medium-priority`

**Scope**

- `.github/workflows/training-studio-linux-package.yml`, `apps/training_studio_desktop/src-tauri/`, `scripts/desktop/`
- Guides: `docs/guides/training-linux-package.md`, `docs/guides/training-linux-appimage.md`, `docs/guides/training-desktop-release-roadmap.md`

**Problem**

The `.deb` builds and installs in CI, but the package is unsigned, Cargo dependency resolution is not locked for reproducible packaging, the AppImage build is skipped (no verified `appimagetool` URL/digest), and the Elixir `Req` dependency pinned to 0.6.3 needs an advisory/lock review. macOS/Windows installers and native credential stores are out of scope for 0.1.0.

**Exit criteria**

- [ ] Locked Cargo dependencies and reviewed Python/Elixir locks and advisories.
- [ ] Signing and provenance for the `.deb`; documented rollback path.
- [ ] AppImage built with a verified `appimagetool` and tested on a target host, or explicitly dropped from 0.1.0.

---

## ISSUE-016 — `services/training`: provision the private training registry

**Labels:** `training-studio`, `registry`, `infra`, `medium-priority`

**Scope**

- `services/training/github_registry.py`, publication service and outbox
- Guides: `docs/guides/training-github-registry.md`, `docs/guides/training-registry-publication.md`

**Problem**

Sanitized experiment snapshots are designed to be published to a private `anachroni-co/capibara-training-registry` repository, but the last lookup returned 404: the repository does not exist yet, so no real publication has been verified.

**Exit criteria**

- [ ] Private registry repository created with least-privilege credentials (no model tensors, no private metadata in the public source repository).
- [ ] One real publication through the outbox verified end to end.

---

## ISSUE-017 — `scripts`: fix `soup_checkpoints.py` before scientific use

**Labels:** `training`, `checkpoints`, `evolution`, `medium-priority`

**Scope**

- `scripts/soup_checkpoints.py`; consumer: Checkpoint Evolution Engine (`docs/guides/checkpoint-evolution-engine.md`)

**Problem**

The Evolution Engine audit found that the greedy soup passes `apply_fn=None` to its validation step, the SLERP variant lacks numerical tests (antiparallel and zero vectors), and the input format is pickle, which is safe only for trusted local files. Composition candidates cannot be evaluated scientifically until this is fixed.

**Exit criteria**

- [ ] Greedy soup validates with a real `apply_fn`; regression test added.
- [ ] SLERP covered by numerical tests including antiparallel and zero vectors.
- [ ] Non-pickle input path (e.g. Orbax/safetensors) or an explicit trusted-input guard.

---

## Recent milestones (2026-04 → 2026-12)

Context for anyone picking up the backlog. These are delivered features, not pending work.

- **2026-05-02/03 — Special tokens framework** (`core/special_tokens/`): `<verify>`, `<plan>`, `<uncertain>`, `<search>`, `<lang:XX>`, `<debug>`, `<fact_check>`, `<web_search>` + registry, stream filter and tests; TOON serialization for search/web-search context (see ISSUE-007); training data capture pipeline (`training/data_capture/`).
- **2026-05-02 — Think-Anywhere** (`core/think_anywhere/`), checkpoint autoload and MoE load-balance loss.
- **2026-05-04/06 — CPU-only path**: `scripts/train_real_cpu.py`, `scripts/pipeline_cpu_test*.py`, L-MTP training on CPU and in Flax (`models/lmtp_flax.py`, `training/lmtp_flax_trainer.py`), CPU production pipeline (`inference/cpu_kv_cache.py`, `inference/int8_inference.py`, `serving/cpu_server.py`), GGUF export; mass replacement of stubs and silent `except: pass` handlers.
- **2026-05-08/10 — Legal corpus & Axion training**: legal corpus downloader (1.684B tokens, 166 shards), Axion ARM64 training (bf16, `--resume`, `--grad-checkpoint`, pmap, XLA cache, SVE2), model soup, distillation and LoRA fine-tuning, RAG + tools + MCP legal data layer, `RUNBOOK.md`, V2 design / V3 vision docs and papers.
- **2026-05-12/16 — Inference & specialties**: 3-level speculative decoding and 2-model cascade (`scripts/cascade_inference.py`, JIT bucketing), OpenAI-compatible server (`scripts/serve.py`), `scripts/sft_finetune.py`, RLM scaffold, gestoria / documentos LoRA data generators.
- **2026-12-07/11 — Canonical core and research program**: causal attention, masked recurrence and FP32 normalization fixes; reference/streaming/chunked selective scans with parity tests; README with native hybrid backbone; scientific research program in `docs/research/` and December state-of-the-art candidates (`08_state_of_art_backlog.md`, none accepted yet); CI actions pinned to full SHAs.
- **2026-12-08/16 — Training Studio and HPC control plane** (PR #159, #164, #166, #167): FastAPI training API (`services/training/`), Phoenix LiveView studio (`apps/training_studio/`) and Tauri desktop shell with Linux `.deb` packaging (`apps/training_studio_desktop/`); SQLite journals, budgets, explicit submission and UNCERTAIN reconciliation; MareNostrum 5 provider, read-only SLURM/module discovery, runtime/code staging, native JAX entry point and collective smoke test; Google TPU preflight (dispatch disabled). Plan and acceptance gates: `docs/guides/training-studio-handoff.md`.
- **2026-12-16 — Checkpoint Evolution Engine** (PR #168): content-addressed checkpoint descriptors and genealogy, evaluation protocols, ranking, champions and Pareto fronts, physical verification and SLURM attestation; no automatic promotion or composition (`docs/guides/checkpoint-evolution-engine.md`).
- **2026-07-01/17 — Codebase pruning**: CI fixes (CoT CPU/Flax split, routers as plain Python, TPU fixture), removal of dead `core/` modules, `capibara/routers`, `capibara/optimizations` and the VQ "intelligence" suite; `capibara.utils` / `capibara.prompts` shims; `spike_ssm` consolidated; experimental training code moved to `training/research/` (canonical path documented in `training/README.md`); `data_lineage`, `cython_kernels`, `unified_trainer` and orphan routers/bridges deleted; fix for the depthwise conv kernel in `FlaxMambaBlock`.

## Resolved

- **ISSUE-009 — `training/hpc`: `scripts/train_eurohpc.py` does not start** (verified 2026-12-21 on `7cd92a6`) — `python scripts/train_eurohpc.py --system marenostrum5 --dry-run` and `--generate-slurm` run, and `tests/unit/test_hpc_module.py` passes (29/29). Note that this script still describes the legacy PyTorch/DeepSpeed path; the MareNostrum 5 plan uses the native JAX entry point (ISSUE-010).
- **Sanitize per-folder TODO documentation** — removed all 20 per-folder `TODOs.md`, the two global aggregators (`TODOs.md`, `TODOs_PRIORITIZED.md`) and the generator script `scripts/clean_todos.py`. Pending work now lives only in this file.
- **Restore `capibara/` directory** — the `capibara/` tree (~14,600 LOC in 43 Python files covering VQ, SSM, `mvp_api`) was restored after being removed by mistake in commit `e164e01`.
- **ISSUE-002 — `training`: meta consensus still uses `mock_response`** (2026-04-23/29, PR #128, `4c2bac7`, `d01fc4f`) — `mock_response` / `mock_metrics` replaced by real downstream calls or explicit failure markers; hardcoded model paths moved to `MetaConsensusConfig`; bias and safety scores computed by heuristics instead of constants. Test: `tests/integration/test_meta_consensus_no_mocks.py`. The code now lives in `training/research/consensus/` (research, not canonical path).
- **ISSUE-003 — `services/automation`: simulated routes in executor** (2026-04-23, PR #129, `22b7146`) — real `set` / `webhook` / `httpRequest` handlers (aiohttp), unknown node types return `status="unsupported"`, n8n service posts to the real `/api/v1/workflows/{id}/execute`. Test: `tests/integration/test_automation_no_simulation.py` (8/8). Leftover comments tracked in ISSUE-008.
- **ISSUE-004 — `inference`: hybrid/quantized engines with simulated sections** (2026-04-23/29, PR #130, `df8ae03`, `6008114`) — real parameter loading (pickle/msgpack/orbax, `.npz`/`.safetensors`/`.pkl`) with no synthetic fallback; real multinomial sampling via `jax.random.categorical`; fake `asyncio.sleep` delays and hardcoded layer count removed. Test: `tests/integration/test_engines_no_mock_params.py` (8/8).
- **ISSUE-005 — `training/data_lineage`: split mock demo from real runtime** (2026-04-24, PR #131; `617b34b`) — demo isolated behind `CAPIBARA_DATA_LINEAGE_DEMO=1` and bare JAX import guarded. Superseded on 2026-07-17: the whole `training/data_lineage/` directory and its isolated test were deleted in the pruning (recoverable via git history).

## How to add a new item

1. Give it the next free `ISSUE-NNN` identifier.
2. Include: Labels, Scope (files/paths), Problem (one or two sentences), Exit criteria (checklist of verifiable outcomes).
3. Keep the wording short and concrete — if you cannot point to a file, it is not ready to be here yet.

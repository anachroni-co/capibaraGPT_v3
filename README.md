# CapibaraGPT v3

Experimental open-source foundation model stack for research and education,
built around a native hybrid SSM + attention backbone.

## What this repository includes

- Native hybrid backbone: interleaved Transformer and Mamba blocks with
  L-MTP heads, trainable on CPU (Google Axion) with JAX (see below).
- Multi-backend core runtime (CPU, optional GPU/TPU).
- Training modules: the canonical L-MTP path in `training/`, with experimental
  code (consensus, strategies, federated paths) kept in `training/research/`.
- Training Studio: a CPU-laptop control plane for remote GPU/TPU training —
  FastAPI training API, Phoenix LiveView UI and a Tauri desktop shell with a
  Linux `.deb` candidate (see below).
- HPC layer for MareNostrum 5 (EuroHPC): native JAX distributed entry point,
  SLURM provider, runtime/code staging and budgets with explicit,
  operator-confirmed submission.
- Checkpoint Evolution Engine: verifiable checkpoint descriptors, genealogy,
  evaluation protocols, ranking and Pareto fronts (no automatic promotion).
- Inference modules: INT8 and other quantization paths, KV cache and
  KV-cache compression, speculative decoding, Think-Anywhere and
  special-token streaming filters.
- Safety tooling for AI Act compliance: guardrails and cryptographic
  watermarking of generated text.
- Data pipelines and dataset tooling.
- Optional services and integrations.
- Test and benchmark suites.

## Repository in numbers

Measured on 2026-12-21 at commit `7cd92a6` with the commands in
[Reproduce metrics](#reproduce-metrics). These figures change with every
merge; re-run the commands for current values.

| Metric | Value |
|---|---:|
| Python files | 793 |
| Markdown files | 145 |
| Python LOC | ~200,600 |
| Test files (`test_*.py`) | 137 |
| Test functions (`def test_*`, `async def test_*`, including methods) | ~1,265 |

The Training Studio also adds Elixir (`apps/training_studio/`) and Rust
(`apps/training_studio_desktop/src-tauri/`) sources, not counted above.

### Python LOC by top-level folder

| Folder | LOC |
|---|---:|
| `training` | 36,061 |
| `capibara` | 21,683 |
| `tests` | 19,153 |
| `core` | 17,912 |
| `services` | 16,532 |
| `scripts` | 15,489 |
| `data` | 11,549 |
| `sub_models` | 10,447 |
| `agents` | 9,984 |
| `utils` | 8,744 |

```mermaid
xychart-beta
    title "Python LOC by Folder (Top 10)"
    x-axis [training, capibara, tests, core, services, scripts, data, sub_models, agents, utils]
    y-axis "LOC" 0 --> 38000
    bar [36061, 21683, 19153, 17912, 16532, 15489, 11549, 10447, 9984, 8744]
```

## Current reality

This is an active research codebase, not a production-hardened product.
Some modules are fully functional, while others are still under active implementation.

Known limitations:

- Several advanced paths still include placeholder/mock logic (see `BACKLOG.md`).
- Hardware-specific features depend on external stacks and environment.
- Performance numbers can vary significantly across machines.

Pending technical work lives in a single file:

- **[`BACKLOG.md`](./BACKLOG.md)** — concrete, verifiable pending items with scope and exit criteria.

The operational acceptance plan of the Training Studio (gates V01–V10) lives in
[`docs/guides/training-studio-handoff.md`](docs/guides/training-studio-handoff.md).

The previous auto-generated `TODOs.md`, `TODOs_PRIORITIZED.md` and 20 per-folder `TODOs.md` files were removed on 2026-04-20 because they were low-signal regex scrapes that conflated code comments with real pending work.

## Requirements

- Python `>=3.9`
- `pip`

Optional acceleration backends:

- GPU: PyTorch + CUDA
- TPU: JAX + Flax

## Installation

```bash
git clone https://github.com/anachroni-co/capibaraGPT_v3.git
cd capibaraGPT_v3

python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

pip install -e .
```

Optional extras:

```bash
pip install -e ".[dev]"
pip install -e ".[gpu]"
pip install -e ".[tpu]"
```

## Quick start

```python
from core.backends import get_backend, BackendType

backend = get_backend(BackendType.AUTO)
print(f"Using backend: {backend.name}")
```

## Run tests

```bash
pytest tests/ -v
```

CI runs specialized workflows in `.github/workflows/`: `python-app.yml`
(imports, lint, pytest, coverage gates), `canonical-core.yml`, `hpc.yml`
(HPC control plane and JAX CPU collective smoke), `training-mutation.yml` and
`core-mutation.yml` (targeted mutation suites), `checkpoint-evolution.yml`,
`training-studio.yml` (Phoenix), `training-studio-desktop.yml`,
`training-studio-linux-package.yml` (`.deb`) and `docs.yml`.

Coverage:

```bash
pytest tests/ --cov=core --cov-report=term-missing
```

## Run benchmarks

```bash
python -m benchmarks run
```

## Repository layout

- `models/`: the native hybrid backbone (`lmtp_flax.py`), the selective
  scan (`selective_scan.py`) and pretrained-backbone loaders.
- `core/`: model/runtime components, including the modular model and its
  submodel contract (`docs/architecture/overview.md`).
  - `core/think_anywhere/` — Think-Anywhere reasoning module (see below).
  - `core/special_tokens/` — structured meta-token framework (see below).
- `training/`: canonical training path (see `training/README.md`).
  - `training/data_capture/` — training data capture pipeline (see below).
  - `training/hpc/` — EuroHPC/MareNostrum 5 layer: JAX distributed runtime,
    trainer and checkpoints, SLURM client, providers, accounting.
  - `training/research/` — experimental code, not on the canonical path.
- `inference/`: inference engines and quantization paths
  (`capibara/inference/` adds KV-cache compression, speculative decoding
  and watermarking).
- `data/`: datasets, processing, and loading.
- `capibara/`: specialized modules (VQ, SSM, routers, optimizations).
- `services/`: optional service-level integrations.
  - `services/training/` — Training API and control plane (FastAPI, SQLite
    journals, datasets, registry, Evolution Engine).
- `apps/`: `training_studio/` (Phoenix LiveView) and
  `training_studio_desktop/` (Tauri v2 shell and Linux packaging).
- `sub_models/`: specialized expert modules.
- `scripts/`: training launchers (including `train_jax_hpc.py` and
  `slurm/train_marenostrum5.sh`), corpus tooling and GGUF export.
- `tests/`: unit/integration/security/numerical-regression/benchmark tests.
- `docs/`: project documentation.

## Native hybrid backbone

`models/lmtp_flax.py` defines the default model (`SlimFlaxModel`, configured
with `HybridModelConfig`). It interleaves two block types; with the default
configuration even layers are Mamba (SSM) and odd layers are attention:

```
Embedding (vocab → hidden)
  ├─ FlaxTransformerBlock  RMSNorm → causal RoPE attention → SwiGLU MLP
  ├─ FlaxMambaBlock        conv1d → selective SSM scan → SiLU gate
  └─ … (repeated num_layers times)
RMSNorm → lm_head  +  L-MTP heads (look-ahead multi-token)
```

- **Selective scan** (`models/selective_scan.py`): `sequential`,
  `associative` and `chunked` modes, tested in CI against a reference
  implementation and a streaming continuation (outputs, states and
  gradients).
- **Numerical guarantees** covered by regression tests: causal attention,
  masked recurrence, FP32 normalization and recurrent state, optional
  tied embeddings, FP32 L-MTP losses.
- **Output head**: built from `HybridModelConfig` (the launcher presets),
  `lm_head` is a separate matrix: the config has no `tie_embeddings` field
  and `SlimFlaxModel.from_config()` defaults it to `False`. Weight tying is
  only the default when `SlimFlaxModel` is constructed directly. The
  parameter counts below include the untied head.
- **Modular submodels**: `core/modular_model.py` runs registered Flax
  submodels with their own parameters and rejects incompatible ones with an
  explicit warning; `dual_process` is the registered submodel today. See
  `docs/architecture/overview.md`.

### Model presets

Presets of `scripts/launch_axion_training.py`. Parameter counts measured by
initialising each model (`jax.eval_shape`) at `bc1bf9f`, with a 32k BPE
tokenizer and with the legacy byte-level vocabulary (512):

| Preset | Params (BPE 32k) | Params (bytes) | d | L | H | seq |
|---|---:|---:|---|---|---|---|
| `smoke` | 19.5M | 3.4M | 256 | 4 | 4 | 256 |
| `small` | 56.7M | 24.4M | 512 | 8 | 8 | 512 |
| `medium` | 128.9M | 80.5M | 768 | 12 | 12 | 1024 |
| `full` | 206.4M | 141.9M | 1024 | 12 | 16 | 2048 |
| `large` | 520.7M | 440.1M | 1280 | 24 | 20 | 1024 |

Throughput on Axion has not been re-measured for the native backbone yet;
the figures published for the previous Slim model no longer apply.

## Think-Anywhere reasoning

`core/think_anywhere/` implements the **Think-Anywhere** mechanism from
[_Think Anywhere in Code Generation_](https://arxiv.org/abs/2603.29957)
(Jiang et al., Peking University / Alibaba, 2026).

Instead of reasoning only before the output (upfront thinking), Think-Anywhere
lets the model insert `<thinkanywhere>` blocks at any token position during
generation — focusing computation where the code is hardest to write.

### Key components

| Class | File | Purpose |
|---|---|---|
| `ThinkAnywhereConfig` | `config.py` | All hyperparameters: token strings, reward weights (α = 0.1 / 0.9), GRPO settings, semantic-mix α = 0.5 |
| `ThinkAnywhereProcessor` | `token_processor.py` | Format prompts (Table 1), parse responses, validate structure, strip thinking blocks, initialize special-token embeddings (Eqs. 5–6) |
| `ThinkAnywhereReward` | `rewards.py` | Hierarchical reward R = 0.1·R\_struct + 0.9·R\_correct (Eq. 9), subprocess sandbox execution, GRPO group-normalized advantages (Eq. 7) |
| `ThinkAnywhereStreamFilter` | `streaming.py` | Real-time streaming filter: suppresses thinking blocks token-by-token without buffering the full response |

### Quick usage

```python
from core.think_anywhere import ThinkAnywhereProcessor, ThinkAnywhereReward

proc = ThinkAnywhereProcessor()

# Format a prompt for Think-Anywhere generation
prompt = proc.format_prompt("Write a function that returns the edit distance between two strings.")

# Parse a model response — extract clean code and thinking blocks
result = proc.parse(model_response)
print(result.clean_code)           # executable code, all <thinkanywhere> stripped
print(result.think_anywhere_blocks)  # list of inline reasoning fragments
print(result.is_valid)             # structural validation (R_struct)

# Compute GRPO reward for a batch of rollout responses
reward_fn = ThinkAnywhereReward()
results = reward_fn.batch(responses, test_cases=["assert f('horse','ros') == 3"])
advantages = reward_fn.group_normalized_advantages(results)
```

### Inference integration

Set `InferenceConfig.think_anywhere_mode = True` to automatically strip
thinking blocks from generated text before returning it to the caller:

```python
from inference.hybrid_inference_engine import InferenceConfig, InferenceBackend

config = InferenceConfig(
    backend=InferenceBackend.AUTO,
    think_anywhere_mode=True,   # strips <think> and <thinkanywhere> blocks
)
```

Streaming (`generate_stream`) uses `ThinkAnywhereStreamFilter` to suppress
thinking content in real time — the caller never sees reasoning tokens.

### Special-token variant (Think-Anywhere\*)

`ThinkAnywhereConfig(use_special_tokens=True)` switches to single-token
`<ta>` / `</ta>` delimiters. Call
`ThinkAnywhereProcessor.initialize_special_token_embedding()` to compute
the semantic-aware embeddings from Eqs. 5–6 before fine-tuning:

```python
e_open, e_close = proc.initialize_special_token_embedding(
    tokenizer.get_input_embeddings().weight.detach().numpy(),
    token_ids={"think": t1, "any": t2, "where": t3, "<im_start>": t4, "<im_end>": t5},
)
```

## Special-token framework

`core/special_tokens/` generalizes the Think-Anywhere pattern into a reusable
framework for any structured meta-token type. Each token has semantic-aware
embedding initialization, a real-time streaming filter, and a global registry.

### Built-in tokens

| Token | strip? | Purpose |
|---|---|---|
| `<verify>` / `</verify>` | ✅ | Self-verification: model checks its output before continuing |
| `<plan>` / `</plan>` | ✅ | Task decomposition: outline algorithm before writing code |
| `<uncertain>` / `</uncertain>` | ❌ kept | Low-confidence marker: preserved for caller post-processing |
| `<search>query</search>` | ✅ | On-demand local RAG trigger at the exact token position needed |
| `<web_search>query</web_search>` | ✅ | Real-time internet search (Brave/Serper/DuckDuckGo) |
| `<fact_check>claim</fact_check>` | ❌ kept | Contradiction/misinformation signal: surfaces to UI for verification |
| `<lang:XX>` / `</lang>` | ✅ | Inline language switch (gl/pt/es/en/…) |
| `<debug>` / `</debug>` | ✅ | Error diagnosis before writing a fix |

### Quick usage

```python
from core.special_tokens import (
    get_registry, SearchTokenHandler, LangTokenProcessor,
    WebSearchHandler, WebSearchRetriever, FactCheckHandler,
)

reg = get_registry()
print(reg.list_tokens())
# ['verify', 'plan', 'uncertain', 'search', 'lang', 'debug', 'fact_check', 'web_search']

# Strip all strippable tokens (keeps <uncertain> and <fact_check>)
clean = reg.strip_all(model_output)

# <web_search> with live internet retrieval + RAG indexing
handler = WebSearchHandler(
    retriever=WebSearchRetriever(engine="brave", api_key="…"),
    rag_store=my_rag_store,      # optional: index results for future queries
    data_logger=my_capture,      # optional: log for training data
)
output = handler.process(model_output)  # <web_search>q</web_search> → [Web: …]

# <fact_check> claim extraction and verification
fc = FactCheckHandler(verifier=my_verifier)
processed, verdicts = fc.verify(model_output)
```

### Inference integration

`InferenceConfig.strip_special_tokens=True` (default) wires the registry into
the inference engine — all strip tokens are removed from `generate()` output.
`<uncertain>` and `<fact_check>` are intentionally preserved.

```python
from inference.hybrid_inference_engine import InferenceConfig, InferenceBackend

config = InferenceConfig(
    backend=InferenceBackend.AUTO,
    think_anywhere_mode=True,     # strips <think> / <thinkanywhere>
    strip_special_tokens=True,    # strips verify/plan/search/web_search/lang/debug
)
```

### Adding a custom token

```python
from core.special_tokens import SpecialTokenConfig, register_token

register_token(SpecialTokenConfig(
    name="cite",
    open_tag="<cite>",
    close_tag="</cite>",
    seed_tokens=["source", "reference", "citation"],
    strip_from_output=False,  # keep citations in output
))
```

### TOON context compression

`SearchTokenHandler` and `WebSearchHandler` serialize multi-result context
using **TOON (Token-Oriented Object Notation)** before injecting it into
the prompt — reducing input token overhead by ~30–40% for uniform arrays.

```
# Before (JSON-style, ~40 tokens):
[Retrieved: {"text": "Paris is the capital", "score": "0.9"}]
[Retrieved: {"text": "Population 2M", "score": "0.8"}]

# After (TOON, ~25 tokens):
[Retrieved:
results[2]{text,score}:
  Paris is the capital,0.9
  Population 2M,0.8]
```

**Impact:**
- ~30–40% fewer input tokens for RAG / web-search context injections
- Direct cost saving on external API calls (`ConfidenceRouter`) charged per input token
- Larger effective context window: more results fit in the same token budget → better quality

**Known limitation:** a 3B base model without TOON fine-tuning may misparse
dense tabular context. Disable with `use_toon=False` if accuracy degrades,
and track via `BACKLOG.md ISSUE-007`. Single-result queries always fall back
to plain text regardless of this setting.

```python
# Opt out if the model struggles with TOON context
handler = SearchTokenHandler(retriever=my_rag, use_toon=False)
handler = WebSearchHandler(retriever=my_web, use_toon=False)
```

## Training data capture

`training/data_capture/` intercepts high-signal inference interactions and
converts them into training pairs automatically — building a self-improving
dataset as the model is used.

### Signal sources

| Source | Trigger | Pair type | File |
|---|---|---|---|
| `web_search` | `<web_search>` fired | SFT — grounded response | `web_search.jsonl` |
| `fact_check` | `<fact_check>` verified | DPO — corrected vs original | `fact_check.jsonl` |
| `api_routing` | `<uncertain>`/`<fact_check>` → external API | DPO — teacher vs student | `api_routing.jsonl` |
| `uncertain` | `<uncertain>` spans present | SFT — queued for review | `uncertain.jsonl` |

### Pipeline

```
User query
    ↓
ConfidenceRouter.generate()
    ├── local model response
    │       ↓
    │   <uncertain> or <fact_check> detected?
    │       ├── YES → route to external API (OpenRouter / Llama / etc.)
    │       │           ├── return api_response to user
    │       │           └── log (prompt, local, api) → api_routing.jsonl  [DPO pair]
    │       └── NO  → return local response
    │                   └── log uncertain spans   → uncertain.jsonl
    │
    └── <web_search> in response?
            ↓
        WebSearchHandler.process()
            ├── fetch live results (Brave / Serper / DDG)
            ├── inject [Web: snippet] inline
            ├── index into local RAG store
            └── log (query, result)              → web_search.jsonl  [SFT pair]
```

### Quick usage

```python
from training.data_capture import TrainingDataCapture, CaptureConfig, ConfidenceRouter, RouterConfig
from core.special_tokens import WebSearchHandler, WebSearchRetriever

capture = TrainingDataCapture(CaptureConfig(output_dir="data/captured"))

# Wrap your inference function
router = ConfidenceRouter(
    local_fn=my_model.generate,
    config=RouterConfig(
        sample_rate=0.1,                                    # 10% random exploration
        api_model="meta-llama/llama-3.1-8b-instruct:free", # via OpenRouter
        api_key="sk-or-…",
    ),
    capture=capture,
)

# Wire web search with RAG indexing + data logging
web_handler = WebSearchHandler(
    retriever=WebSearchRetriever(engine="brave", api_key="…"),
    rag_store=my_rag,
    data_logger=capture,
)

# Use normally — data is captured automatically
response = router.generate(user_prompt)
response = web_handler.process(response)

# Stats
print(capture.get_stats())
# {'web_search': 42, 'api_routing': 18, 'uncertain': 7, 'fact_check': 3}
```

## CPU-only inference & training (no GPU/TPU)

All components below run on commodity CPU hardware — no CUDA, no JAX, no PyTorch required.

### Architecture: TransformerNumpyBackbone

Pure-NumPy GPT-2 style transformer used for local training and as a drop-in when GGUF files are not available.

| | Value |
|---|---|
| Architecture | 6 layers · 6 heads · d_model = 384 |
| Parameters | 10.9 M |
| Training corpus | 11 MB (repo `.py` + `.md`) |
| Baseline NTP loss | 6.30 nats/byte |
| After 2 000 steps | **3.08 nats/byte (−51 %)** |
| Throughput | ~1 350 tok/s on CPU |

### GGUF export & llama.cpp integration

Trained weights can be exported directly to GGUF (GPT-2 format) and loaded by llama.cpp without any network download:

```bash
python scripts/train_and_export_gguf.py \
    --steps 2000 --out models/capibara_trained.gguf
```

Place any real `.gguf` file in `models/` and `auto_backbone()` selects it automatically:

```python
from models.pretrained_backbone import auto_backbone
bb = auto_backbone()                    # picks GGUF > HF > NumPy
out = bb.generate("def factorial(n):", max_new_tokens=80)
```

Recommended drop-in models (download separately):

| Model | Size | Notes |
|---|---|---|
| `SmolLM2-135M-Instruct-Q4_K_M.gguf` | ~90 MB | best quality/size ratio |
| `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | ~370 MB | stronger coding |
| `TinyLlama-1.1B-Chat-Q4_K_M.gguf` | ~670 MB | largest tested |

### Production CPU pipeline (5 steps)

```bash
python scripts/production_cpu_pipeline.py
```

| Step | Component | Result |
|---|---|---|
| 1 — KV Cache | `inference/cpu_kv_cache.py` | 1.21× decode speedup |
| 2 — INT8 | `inference/int8_inference.py` | ×4 memory reduction · 100 % greedy match |
| 3 — Gate loop | `inference/gate_inference_loop.py` | online ThinkAnywhereGate training |
| 4 — Server | `serving/cpu_server.py` | FastAPI + ThreadPoolExecutor + bounded queue |
| 5 — Eval | `evaluation/code_eval.py` | 8-task pass@k harness |

### L-MTP training (look-ahead multi-token prediction)

```bash
python scripts/train_lmtp_cpu.py --warmup-steps 300 --full-steps 300
```

Implements arXiv:2505.17505. After 600 steps on CPU:
- NTP loss: 5.55 → 4.11 (−26 %)
- L-MTP loss: 22.18 → 15.37 (−27 %)
- Look-backward inference: 7 tokens/step

## Corpus download & preparation

`scripts/download_corpus.py` streams pre-training data from HuggingFace without downloading entire datasets — all sources use Parquet format (no legacy scripts).

### Available sources

| Source | HF dataset | Languages | Notes |
|---|---|---|---|
| `wikipedia` | `wikimedia/wikipedia` | gl, es, pt, en, … | Clean encyclopedia text, ideal starting corpus |
| `culturax` | `uonlp/CulturaX` | gl, es, pt, en, … | Cleaned mC4 + OSCAR blend — best multilingual web source |
| `oscar` | `oscar-corpus/OSCAR-2301` | gl, es, pt, en, … | Deduplicated web crawl |
| `c4` | `allenai/c4` | en | High-quality filtered English web text |
| `books` | `storytelling-nlp/books_corpus` | en | Book-quality prose for language modelling |
| `code` | `HuggingFaceTB/smollm-corpus` | Python | Educational Python code (SmolLM training set) |

### Download

```bash
# Galician Wikipedia
python scripts/download_corpus.py --source wikipedia --lang gl \
    --output data/raw/gl/ --max-tokens 50_000_000

# Portuguese Wikipedia
python scripts/download_corpus.py --source wikipedia --lang pt \
    --output data/raw/pt/ --max-tokens 200_000_000

# English books
python scripts/download_corpus.py --source books --lang en \
    --output data/raw/books/ --max-tokens 200_000_000

# Python code
python scripts/download_corpus.py --source code --lang Python \
    --output data/raw/code/python/ --max-tokens 100_000_000

# List all sources
python scripts/download_corpus.py --list
```

### Tokenize to shards

```bash
python scripts/prepare_corpus.py \
    --input  data/raw/gl/ \
    --output data/tokenized/gl/
```

Produces `.npy` shards (int16, byte-level vocab=512) ready for `ShardDataLoader`.

### Web mirrors (wget)

For sites not available on HuggingFace, mirror with `wget --mirror` and extract
with `scripts/extract_trisquel.py` (handles pages saved without `.html` extension):

```bash
# Mirror the site
wget --mirror --convert-links --no-parent \
     --keep-session-cookies --wait=1 \
     -P data/raw/trisquel_wget/ https://trisquel.info/

# Inspect language distribution
python scripts/extract_trisquel.py \
    --input  data/raw/trisquel_wget/trisquel.info \
    --inspect

# Extract English + Spanish pages
python scripts/extract_trisquel.py \
    --input  data/raw/trisquel_wget/trisquel.info \
    --output data/raw/trisquel \
    --langs en es

# Tokenize
python scripts/prepare_corpus.py \
    --input  data/raw/trisquel \
    --output data/tokenized/trisquel/ \
    --extensions .txt
```

### Reference corpus

Corpora validated on Google Axion c4a-standard-32:

| Corpus | Tokens | Shards | Quality |
|---|---|---|---|
| Galician Wikipedia | 51M | 1 | High |
| Spanish Wikipedia | 510M | 5 | High |
| Portuguese Wikipedia | 200M | 2 | High |
| C4 English | 200M | 2 | High |
| Python code (SmolLM) | 100M | 1 | High |
| Programming languages (Lua, Elixir, Zig, Lisp, Bash, …) | ~50M | 1–2 | Med–High |
| Trisquel website (en/es) | ~5M | 1 | Medium |
| capibaraGPT_v3 repo source | ~1M | 1 | High |
| **Total** | **~1.1B** | ~14 | |

## Google Axion ARM64 training

`scripts/launch_axion_training.py` trains the native hybrid backbone on
Google Cloud **c4a-standard-32** (32 vCPU, 128 GB RAM, Neoverse V2) using
the JAX CPU backend. No GPU or TPU required. Checkpoint loading is
weights-only (not exact training resumption), and checkpoints from the
legacy Slim presets are rejected.

### Choosing a preset

See [Model presets](#model-presets) above. Pass `--tokenizer` to train with a
BPE vocabulary (32k); without it the launcher falls back to the byte-level
vocabulary (512).

### Quick start

```bash
# Install (Axion / Neoverse V2)
pip install jax[cpu] flax optax psutil

# Smoke test — full training loop in ~1 min
python scripts/launch_axion_training.py \
    --data-dir data/tokenized/ \
    --preset smoke --steps 200

# Small model
python scripts/launch_axion_training.py \
    --data-dir data/tokenized/ \
    --preset small --steps 5000 \
    --output checkpoints/axion/

# Custom config
python scripts/launch_axion_training.py \
    --data-dir data/tokenized/ \
    --hidden-size 512 --num-layers 8 --num-heads 8 \
    --seq-len 512 --batch-size 32 --steps 5000
```

### Thread configuration

The launcher automatically sets all CPU parallelism variables before JAX
initialises (`OMP_NUM_THREADS`, `XLA_FLAGS`, `MKL_NUM_THREADS`, etc.). On
a c4a-standard-32 the default `--threads 32` saturates all 32 vCPUs.

Config reference: `config/configs_toml/arm_axion/training.toml`

### TPU training

TPU v6e support lives in `training/tpu/` (`TPUv6eRobustTrainer`,
`TPUv6eConfig` and related strategies). There is no standalone TPU launcher
script in `scripts/` yet.

## Training Studio and HPC control plane

Design principle: a CPU-only laptop coordinates; GPU/TPU compute stays
remote. One local SQLite database is the operational authority, GPFS holds
heavy remote artifacts and GitHub holds code and sanitized scientific
metadata. Submissions are explicit and atomically claimed; an ambiguous
(`UNCERTAIN`) result blocks further work until an operator reconciles it.
Nothing is retried or dispatched to a GPU automatically.

| Component | Path | Guide |
|---|---|---|
| Training API (FastAPI, private MVP) | `services/training/` | `docs/guides/training-api.md` |
| Studio UI (Phoenix LiveView, loopback, Basic Auth) | `apps/training_studio/` | `apps/training_studio/README.md` |
| Desktop shell (Tauri v2) and Linux `.deb` | `apps/training_studio_desktop/` | `docs/guides/training-linux-package.md` |
| MareNostrum 5 provider, SLURM discovery, staging | `training/hpc/`, `services/training/` | `docs/guides/hpc-remote-provider.md`, `docs/guides/training-marenostrum-discovery.md` |
| Native JAX HPC entry point | `scripts/train_jax_hpc.py` | `docs/guides/hpc-jax-experiments.md` |
| Checkpoint Evolution Engine | `services/training/evolution*.py` | `docs/guides/checkpoint-evolution-engine.md` |
| Google TPU preflight (dispatch disabled) | `training/hpc/providers/google_tpu.py` | `docs/guides/training-tpu-provider.md` |

**Status (2026-12-16, `main@27c491b`):** CI stabilization is closed — 7/7
workflows green, safety mutations 26/26, Evolution mutations 60/60 — but this
is CPU/simulated evidence. The Linux `.deb` is an unsigned development
candidate, not a release. Operational validation (install, native UI, MN5
preflight, a one-GPU smoke job, a small training run with Orbax restore) is
pending and tracked in `docs/guides/training-studio-handoff.md` and
`BACKLOG.md` ISSUE-014 … ISSUE-016.

Run the API and the UI locally:

```bash
pip install -r requirements-training-api.txt
uvicorn services.training.app:app_factory --factory --host 127.0.0.1 --port 8890

cd apps/training_studio && mix deps.get && mix phx.server   # http://127.0.0.1:4001
```

Both require their secrets in the environment (`CAPIBARA_TRAINING_TOKEN`,
`CAPIBARA_TRAINING_PROFILE`, `SECRET_KEY_BASE`, `STUDIO_PASSWORD`,
`TRAINING_API_TOKEN`); see the guides above. Never expose them on a public
interface.

## Research program and HPC

- **Research program** — `docs/research/` specifies the open research lines
  (SSM, attention, memory, experts, data, scaling, compression, distributed
  training, training evolution). It is a specification, not a list of
  implemented features. `docs/research/08_state_of_art_backlog.md` records
  external candidates (Mamba-2 JAX, Pallas, linear attention…) with their
  experimental gates; none is accepted yet.
- **MareNostrum 5 (EuroHPC)** — the code path exists (native JAX entry point,
  SLURM template, provider and staging) but has not run on MareNostrum 5 in
  its current version. Status and plan: `docs/guides/marenostrum5-training.md`;
  pending work: `BACKLOG.md` ISSUE-010 … ISSUE-013.

## Reproduce metrics

```bash
# Python/Markdown files (excluding venv)
rg --files -g "*.py" -g "!**/.venv/**" -g "!**/venv/**" -g "!**/.git/**" | wc -l
rg --files -g "*.md" -g "!**/.venv/**" -g "!**/venv/**" -g "!**/.git/**" | wc -l

# Test files and test functions (including test methods inside classes)
rg --files -g "test_*.py" | wc -l
rg -n "^\s*(async )?def test_" -g "*.py" -g "!**/venv/**" -g "!**/.git/**" | wc -l
```

## License

Dual licensing (open + commercial). See `LICENSE`.

## Contact

- GitHub: `https://github.com/anachroni-co/capibaraGPT_v3`
- Website: `https://www.anachroni.co`
- Email: `info@anachroni.co`

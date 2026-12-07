# Architecture Overview

CapibaraGPT v3 is organized into four major subsystems that work together
through well-defined interfaces.

```mermaid
graph TD
    A[Core] --> B[Backends]
    A --> C[Router]
    A --> D[Modular Model]
    D --> E[Layers]
    E --> F[Ultra Layer Orchestrator]
    F --> G[SSM Hybrid]
    F --> H[Attention]
    F --> I[Neurogenesis]
    F --> J[Meta-Learning]
    F --> K[Reasoning]
    B --> L[CPU]
    B --> M[GPU / CUDA]
    B --> N[TPU / JAX]
```

## Core (`core/`)

The core subsystem provides:

- **`ComputeBackend`** — Abstract interface implemented by CPU, GPU, and TPU backends
- **`ModuleGate`** — Runtime capability checker that enables/disables modules based on available hardware
- **`CoreIntegratedTokenRouter`** — Routes tokens to expert sub-networks
- **`ModularModel`** — Top-level model that assembles layers using the gate map

## Modular model contract

`core/modular_model.py` composes configured submodels through a shared
forward path. A registered layer must accept the model's tensor input and
return the output structure expected by the orchestrator. Flax modules are
initialized and invoked through `init` / `apply`, with parameters retained
outside the stateless module instance.

At the current revision, `dual_process` is the supported registered
submodel. Two other components are intentionally not registered as layers:

- `AdaptiveSubmodel` expects a dictionary of modality tensors and has
  additional configuration requirements. It needs an explicit adapter and
  dedicated input contract before it can participate in this forward path.
- `MnemosyneSemioModule` is an analysis component with
  `process_features` / `analyze` methods, not a callable tensor layer.

If either is requested in `active_module_names`, the loader now emits an
explicit warning rather than silently skipping it or allowing a predictable
forward-pass failure. This is a compatibility boundary, not a statement that
these experimental components are removed from the repository.

## Layers (`layers/`)

All neural network layers live here, grouped by function:

| Group | Layers | Purpose |
|-------|--------|---------|
| `sparsity/` | BitNet, MoR, SparseCapibara, AffineQuantizer | Efficient sparse computation |
| `abstract_reasoning/` | Platonic, GameTheory, Quineana | Higher-order reasoning |
| `pasive/` | DistributedAttention, SyntheticEmbedding | Core attention and embeddings |
| `ssm_hybrid_layers` | Mamba/S4 hybrid, fused TPU kernels | State-space models |
| `meta_la` | MetaLA (MAML-style) | Few-shot adaptation |
| `neurogenesis` | TpuOptimizedNeurogenesis | Dynamic neuron creation |

The **Ultra Layer Orchestrator** composes these into a full stack, applying
wrappers (neurogenesis, reasoning, meta-LA, distributed attention) via the
`CompositeWrapper` pattern.

## Training (`training/`)

Distributed training pipelines, consensus algorithms, and TPU-optimized
trainers.

## Inference (`inference/`)

Quantization engines (INT8, advanced quantizers), KV-cache optimization, and
ARM-optimized inference paths.

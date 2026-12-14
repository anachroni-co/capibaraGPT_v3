# Hybrid State Cache v0.1

Experimental reference interface on SlimFlaxModel (native CapibaraGPT backbone).
No dependency on Capibara-Slim. No change to trainable parameter tree.

```python
logits, cache = model.apply(variables, prompt_ids, return_cache=True)
logits, cache = model.apply(variables, next_ids, cache=cache, return_cache=True)
```

Cache is a tuple in layer order. SSM entries contain FP32 recurrent state
[B,D,N] and convolution history [B,K-1,D]. Attention entries contain
rotated keys and values [B,H,T,head_dim]. RoPE offset is cached key length.
Only deterministic, unpadded single-document inference is supported.
Discard cache to reset. Caller must bind cache to session, model revision,
batch order and dtype; do not share across unrelated requests.
No serialization, quantization, eviction or speculative decoding contract yet.
Dynamic concatenation is a reference implementation, not a static XLA cache.
All-SSM models do not track global position in this version.
Do not claim production readiness before parity tests execute.

Next: fixed-capacity cache with explicit position and checked overflow;
session metadata and shape validation; sliding-window policy; benchmark
prefill/decode on CPU, TPU and H100; then GQA/MLA and compression research.

# TPU provider audit and preflight
Existing training/tpu code contains a specialized v6e trainer and configuration.
Do not enable it as a production provider: fixed host/VM geometry, optional
imports of absent sibling modules, pickle metadata, automatic recovery and
separate W&B/checkpoint policies require validation. In particular READY on
a TPU allocation is not evidence that a training job is running or complete.
Prefer adapting the common native JAX runner, after verifying TPU distributed
initialization, filesystem/GCS checkpoint semantics and device topology.
GoogleTPUPreflight uses an injected read-only node client. It validates the
configured resource identity, reports readiness separately from runtime
verification, and always exposes a disabled compute capability. Planning
budget is in configured device-minutes, interpreted as chip-minutes only
after actual chip/device mapping is verified. It is not billing or a durable
reservation. No cloud API transport, credentials, provisioning, dispatch,
automatic retry or GPU checkpoint conversion is implemented. No real cloud
resources are contacted by tests. Next implement authenticated read-only
transport, runtime smoke, then provider-aware atomic allocation and receipts.

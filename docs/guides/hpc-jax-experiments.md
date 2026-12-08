# Native JAX HPC experiment entry point

Status: implementation pending numerical and site validation. The entry point
trains the native backbone with next-token loss; parameters and optimizer are
replicated on each device. It does not train auxiliary L-MTP heads or implement
model/parameter sharding. Large presets may exceed device memory.

Create an experiment JSON with absolute shared dataset/checkpoint paths. Use
immutable one-dimensional integer .npy shards with vocabulary matching the
model. Example (replace paths):

```json
{"dataset_dir":"/shared/project/tokens","checkpoint_dir":"/shared/project/run01",
 "preset":"small","seq_len":128,"batch_per_device":1,"accumulation":4,
 "max_steps":100,"save_every":20,"devices_per_node":4,"platform":"gpu"}
```

Set CAPIBARA_REPO, CAPIBARA_CONFIG and CAPIBARA_PYTHON in the submission
environment. Submit scripts/slurm/train_marenostrum5.sh only after site-specific
account, partition, QoS, GPU allocation, CPU/memory, walltime and logging paths
are confirmed. One task per node must see all four GPUs. Do not copy generic
EuroHPC module settings without verification.

Set CAPIBARA_RESUME=1 to restore the most recent checkpoint with committed
metadata. Use a new directory for new experiments. Resume is restricted to
matching dataset/config/topology. Exact numerical continuation, interrupted
checkpoint recovery and multi-host Orbax behavior remain validation gates.
No automatic submission, transfers, or downloads occur.

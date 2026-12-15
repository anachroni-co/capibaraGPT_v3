# HPC software discovery
From Infrastructure, select Discover HPC software after authorizing remote
connectivity. The controller runs a fixed read-only module inventory through
the configured login SSH transport. The result groups exact module names,
not inferred installed libraries or validated runtime compatibility. No
module loading, file changes or scheduler submissions occur. Timeout and
remote command failure are distinguished without exposing stderr or secrets.
The real BSC workshop exposed multiple CUDA versions, Python, NCCL, cuDNN,
Singularity and a ColabFold module referencing JAX; that does not establish
a standalone compatible JAX/Flax environment. Validate the selected stack
on a compute node before training. The inventory is not persisted.

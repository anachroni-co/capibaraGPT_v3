# BSC MareNostrum 5 workshop configuration
Based on BSC AI Factory workshop slides, 15 December 2026 (pp. 16–30, 42).
Use alogin1.bsc.es or alogin2.bsc.es for GPU scheduler commands; use
transfer1.bsc.es (or transfer2–4) for data transfers. Configure SSH aliases
mn5-login and mn5-transfer locally, with verified host keys and approved
authentication. Never store passwords or private keys in the repository.
Set ssh_alias and transfer_ssh_alias in the trusted local JSON profile.
Set cluster.reservation only when the allocation explicitly authorizes it.
The workshop invitation gives a QoS that differs from the GPU example in
the slides. Verify the actual GPU association/partition/QoS with BSC
before submission. Do not silently substitute another QoS. Reservation
does not grant access to all shared nodes. The current native trainer
requires four GPUs per node. Begin with a separate one-GPU diagnostic
using the workshop instructions before full-node training.
Prestage code, a compatible offline JAX environment and data. No outbound
internet or Docker on compute nodes. BSC recommends Singularity --nv for
AI containers; current native runner expects an executable Python path.
Use home for code, projects if authorized for persistent inputs, scratch
for outputs and checkpoints (not backed up); workshop scratch is temporary.
No job or connection has been attempted. No real allocation details or
credentials are embedded in this example. Transfer checks currently use
the existing exclusive upload protocol, not rsync byte-level resumption.

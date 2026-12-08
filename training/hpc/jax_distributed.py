"""JAX runtime bootstrap for one SLURM task per node.

Call before importing model modules or querying JAX devices. SLURM must
expose all allocated GPUs to each node's single Python process.
"""
from dataclasses import dataclass
import os
from typing import Mapping


@dataclass(frozen=True)
class RuntimeTopology:
    process_count: int
    process_index: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "RuntimeTopology":
        if "SLURM_JOB_ID" not in env:
            return cls(1, 0)
        count = int(env["SLURM_NTASKS"])
        rank = int(env["SLURM_PROCID"])
        nodes = int(env["SLURM_NNODES"])
        local_rank = int(env["SLURM_LOCALID"])
        if count < 1 or count != nodes or local_rank != 0:
            raise ValueError("JAX requires one SLURM task per node")
        if not 0 <= rank < count:
            raise ValueError("Invalid SLURM process index")
        return cls(count, rank)


def initialize_jax(env=None, *, jax_module=None):
    """Initialize before device discovery; return verified runtime topology.

    JAX resolves coordinator address using its SLURM environment adapter.
    No PyTorch initialization or manual GPU visibility overrides.
    """
    topology = RuntimeTopology.from_env(os.environ if env is None else env)
    if jax_module is None:
        import jax as jax_module
    if topology.process_count > 1:
        jax_module.distributed.initialize(
            cluster_detection_method="slurm",
            num_processes=topology.process_count,
            process_id=topology.process_index,
            local_device_ids=list(range(int(os.environ.get("CAPIBARA_LOCAL_DEVICE_COUNT", "4")))),
        )
    if (jax_module.process_count(), jax_module.process_index()) != (
        topology.process_count, topology.process_index
    ):
        raise RuntimeError("JAX runtime does not match requested topology")
    return topology


def data_parallel_mesh(jax_module=None):
    """Create a global data-parallel mesh after distributed initialization."""
    if jax_module is None:
        import jax as jax_module
    import numpy as np
    devices = jax_module.devices()
    if not devices:
        raise RuntimeError("No JAX devices available")
    return jax_module.sharding.Mesh(np.asarray(devices), ("data",))

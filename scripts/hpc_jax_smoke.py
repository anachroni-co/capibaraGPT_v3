#!/usr/bin/env python3
"""Real collective smoke test, not a model training job."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-local-devices", type=int, required=True)
    parser.add_argument("--platform", choices=["cpu", "gpu"], default="gpu")
    args = parser.parse_args()
    from training.hpc.jax_distributed import initialize_jax, data_parallel_mesh
    import os
    os.environ['CAPIBARA_LOCAL_DEVICE_COUNT'] = str(args.expected_local_devices)
    topology = initialize_jax()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    try:
        if jax.local_device_count() != args.expected_local_devices:
            raise RuntimeError("Unexpected local device count")
        if any(device.platform != args.platform for device in jax.devices()):
            raise RuntimeError("Unexpected JAX device platform")
        mesh = data_parallel_mesh()
        count = jax.device_count()
        if count != topology.process_count * args.expected_local_devices:
            raise RuntimeError("Unexpected global device count")
        sharding = NamedSharding(mesh, P("data"))
        local = np.full((jax.local_device_count(),), topology.process_index + 1,
                        dtype=np.float32)
        global_array = jax.make_array_from_process_local_data(sharding, local)
        result = float(jax.jit(jnp.sum, out_shardings=NamedSharding(mesh, P()))(global_array))
        expected = args.expected_local_devices * topology.process_count * (topology.process_count + 1) / 2
        if result != expected:
            raise RuntimeError(f"Collective mismatch: {result} != {expected}")
        if topology.process_index == 0:
            print(json.dumps({"kind": "collective_smoke", "processes": topology.process_count,
                              "devices": count, "sum": result, "status": "passed"}))
    finally:
        if topology.process_count > 1:
            jax.distributed.shutdown()


if __name__ == "__main__":
    main()

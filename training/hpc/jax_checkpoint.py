"""Full optimizer-state checkpoints with explicit compatibility metadata."""
import json
from pathlib import Path


def save_full_state(directory, state, metadata):
    import orbax.checkpoint as ocp
    import jax
    path = Path(directory).resolve()
    # All hosts must call the collective checkpoint operation.
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(str(path), {"params": state.params, "opt_state": state.opt_state,
                                      "step": state.step})
    if jax.process_index() == 0:
        temp = path / "training_metadata.tmp"
        temp.write_text(json.dumps(metadata, sort_keys=True))
        temp.replace(path / "training_metadata.json")
    from jax.experimental import multihost_utils
    multihost_utils.sync_global_devices("checkpoint_metadata_written")


def restore_full_state(directory, template, expected_metadata):
    import orbax.checkpoint as ocp
    path = Path(directory).resolve()
    metadata = json.loads((path / "training_metadata.json").read_text())
    if metadata != expected_metadata:
        raise ValueError("Checkpoint experiment or dataset configuration mismatch")
    target = {"params": template.params, "opt_state": template.opt_state, "step": template.step}
    with ocp.PyTreeCheckpointer() as checkpointer:
        restored = checkpointer.restore(str(path), item=target,
            restore_args=ocp.checkpoint_utils.construct_restore_args(target))
    return template.replace(**restored)

"""Opt-in native checkpoint verification on an authorized single-process worker.

Never restores in public CI or from a caller-selected remote locator.
"""
import hashlib
import math
import os
import stat
from pathlib import Path

from . import evolution as e

BLOCK = 1024 * 1024
MAX_FILES = 100_000


def directory_identity(root):
    """Canonical sorted relative file inventory; ignore no files."""
    root = Path(root)
    e.require(root.is_dir() and not root.is_symlink(), "Invalid checkpoint directory")
    entries = {}
    total = 0

    def fail(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=fail):
        for name in dirs:
            e.require(not (Path(directory) / name).is_symlink(), "Symlink in checkpoint directory")
        for name in files:
            e.require(len(entries) < MAX_FILES, "Checkpoint inventory too large")
            path = Path(directory) / name
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as stream:
                before = os.fstat(stream.fileno())
                e.require(stat.S_ISREG(before.st_mode), "Checkpoint entry is not a regular file")
                sha = hashlib.sha256()
                count = 0
                while True:
                    data = stream.read(BLOCK)
                    if not data:
                        break
                    sha.update(data)
                    count += len(data)
                after = os.fstat(stream.fileno())
                e.require(count == before.st_size and
                          (before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                          (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                          "Checkpoint entry changed during read")
            entries[path.relative_to(root).as_posix()] = {"size_bytes": count, "sha256": sha.hexdigest()}
            total += count
    e.require("training_metadata.json" in entries, "Missing training metadata")
    return {"sha256": e.digest(entries), "size_bytes": total, "files": len(entries)}


def describe_tree(jax, tree, *, check_finite):
    pairs, treedef = jax.tree_util.tree_flatten_with_path(tree)
    schema = {}
    elements = 0
    for path, leaf in pairs:
        key = jax.tree_util.keystr(path)
        e.require(key not in schema, "Ambiguous tensor path")
        e.require(hasattr(leaf, "shape") and hasattr(leaf, "dtype"), "Unsupported non-array state leaf")
        e.require(getattr(leaf, "is_fully_addressable", True), "Distributed leaf not fully addressable")
        shape = [int(n) for n in leaf.shape]
        dtype = str(leaf.dtype)
        e.require(dtype in ("float16", "bfloat16", "float32", "float64", "int8", "int16", "int32",
                            "int64", "uint8", "uint16", "uint32", "uint64", "bool"),
                  "Unsupported native state dtype")
        if check_finite:
            e.require(bool(jax.device_get(jax.numpy.all(jax.numpy.isfinite(leaf)))), "Nonfinite native state")
        schema[key] = {"shape": shape, "dtype": dtype}
        elements += math.prod(shape)
    return schema, elements, treedef


def validate_restored(jax, node, template, restored):
    """Validate parameters and optimizer pytrees against the trusted template."""
    for name in ("params", "opt_state"):
        schema, count, tree = describe_tree(jax, getattr(restored, name), check_finite=True)
        reference, _, expected_tree = describe_tree(jax, getattr(template, name), check_finite=False)
        e.require(schema == reference and tree == expected_tree, "Native state template mismatch")
        if name == "params":
            e.require(e.digest(schema) == node["tensors"], "Native parameter schema mismatch")
            e.require(count == node["parameters"], "Native parameter count mismatch")
        else:
            optimizer = e.digest(schema)
    step = restored.step
    e.require(getattr(step, "is_fully_addressable", True), "Distributed step not fully addressable")
    value = jax.device_get(step)
    e.require(getattr(value, "shape", ()) == () and str(getattr(value, "dtype", "")) in
              ("int32", "int64", "uint32", "uint64"), "Invalid restored step")
    e.require(int(value) == node["step"], "Restored step mismatch")
    return optimizer


def inspect_full_state(node, artifact, template, expected_metadata):
    """Only callers on a trusted worker may supply a native training template."""
    e.require(node["kind"] == "full_state", "Unsupported native checkpoint kind")
    e.require(artifact is not None and artifact["sha256"] == node["artifact"],
              "Catalog identity mismatch")
    e.require(artifact["owner"] in ("local", "gpfs"), "Artifact not locally mounted")
    e.require(type(expected_metadata) is dict and
              expected_metadata.get("dataset_manifest_sha256") == node["dataset"],
              "Native metadata dataset mismatch")
    import jax
    from training.hpc.jax_checkpoint import restore_full_state
    e.require(jax.process_count() == 1, "Multi-process verification not supported")
    before = directory_identity(artifact["locator"])
    e.require(before["sha256"] == node["artifact"] and before["size_bytes"] == artifact["size_bytes"],
              "Native directory identity mismatch")
    restored = restore_full_state(artifact["locator"], template, expected_metadata)
    optimizer = validate_restored(jax, node, template, restored)
    e.require(directory_identity(artifact["locator"]) == before, "Native directory changed during restore")
    return {"version": 1, "checkpoint": e.checkpoint(node), "artifact": node["artifact"],
            "tensors": node["tensors"], "parameters": node["parameters"], "size_bytes": before["size_bytes"],
            "format": "orbax-full-state-single-process", "optimizer": optimizer,
            "metadata": e.digest(expected_metadata), "step": node["step"]}

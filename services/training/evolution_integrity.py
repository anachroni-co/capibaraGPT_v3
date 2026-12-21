"""Read-only validation of single-file floating SafeTensors weights.

Catalog locators are trusted local configuration, not supplied by a report.
No pickle, tensor allocation, model execution or remote IO.
"""
import hashlib
import json
import math
import os
import stat
import struct

from . import evolution as e

# Little-endian exponent masks; all-ones exponent is NaN or infinity.
FLOATS = {"F16": (2, "H", 0x7C00), "BF16": (2, "H", 0x7F80),
          "F32": (4, "I", 0x7F800000), "F64": (8, "Q", 0x7FF0000000000000)}
MAX_HEADER = 1024 * 1024
BLOCK = 1024 * 1024


def unique(pairs):
    result = {}
    for key, value in pairs:
        e.require(key not in result, "Duplicate tensor header field")
        result[key] = value
    return result


def inspect_weights(node, artifact):
    """Check exact catalog bytes, schema, parameter count and every float."""
    e.require(node["kind"] == "weights", "Unsupported checkpoint kind")
    e.require(artifact is not None and artifact["sha256"] == node["artifact"],
              "Catalog identity mismatch")
    e.require(artifact["owner"] in ("local", "gpfs"), "Artifact not locally mounted")
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    with os.fdopen(os.open(artifact["locator"], flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        e.require(stat.S_ISREG(before.st_mode), "Regular file required")
        e.require(before.st_size == artifact["size_bytes"], "Artifact size mismatch")
        sha = hashlib.sha256()

        def read_exact(size):
            data = stream.read(size)
            e.require(len(data) == size, "Truncated artifact")
            sha.update(data)
            return data

        size = struct.unpack("<Q", read_exact(8))[0]
        e.require(0 < size <= MAX_HEADER and 8 + size <= before.st_size, "Invalid header size")
        header = json.loads(read_exact(size).decode("utf-8"), object_pairs_hook=unique)
        e.require(type(header) is dict, "Invalid tensor header")
        metadata = header.pop("__metadata__", {})
        e.require(type(metadata) is dict and all(type(v) is str for v in metadata.values()),
                  "Invalid metadata")
        e.require(bool(header), "Empty tensor schema")
        entries, schema, count = [], {}, 0
        for name, spec in header.items():
            e.require(bool(name) and type(spec) is dict and set(spec) == {"dtype", "shape", "data_offsets"},
                      "Invalid tensor entry")
            dtype, shape, offsets = spec["dtype"], spec["shape"], spec["data_offsets"]
            e.require(type(dtype) is str and dtype in FLOATS, "Unsupported tensor dtype")
            e.require(type(shape) is list and len(shape) <= 32 and
                      all(type(n) is int and n >= 0 for n in shape), "Invalid tensor shape")
            e.require(type(offsets) is list and len(offsets) == 2 and
                      all(type(n) is int and n >= 0 for n in offsets), "Invalid tensor offsets")
            start, end = offsets
            num = math.prod(shape)
            width, fmt, mask = FLOATS[dtype]
            e.require(end - start == num * width and end <= before.st_size - 8 - size,
                      "Tensor byte length mismatch")
            entries.append((start, end, width, fmt, mask))
            schema[name] = {"dtype": dtype, "shape": shape}
            count += num
        e.require(e.digest(schema) == node["tensors"], "Tensor schema mismatch")
        e.require(count == node["parameters"], "Parameter count mismatch")
        pos = 0
        for start, end, width, fmt, mask in sorted(entries):
            e.require(start == pos, "Overlapping or missing tensor bytes")
            while pos < end:
                data = read_exact(min(BLOCK, end - pos))
                e.require(all((value[0] & mask) != mask for value in struct.iter_unpack("<" + fmt, data)),
                          "Nonfinite tensor value")
                pos += len(data)
        e.require(pos == before.st_size - 8 - size and not stream.read(1), "Unexpected trailing bytes")
        e.require(sha.hexdigest() == node["artifact"], "Artifact digest mismatch")
        after = os.fstat(stream.fileno())
        e.require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                  (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "Artifact changed during inspection")
    return {"version": 1, "checkpoint": e.checkpoint(node), "artifact": node["artifact"],
            "tensors": node["tensors"], "parameters": count, "size_bytes": before.st_size,
            "format": "safetensors-float-single-file"}

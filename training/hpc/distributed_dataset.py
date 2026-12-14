"""Deterministic, indexable offline batches over immutable token shards."""
import bisect
import hashlib
import json
import re
from pathlib import Path
import numpy as np


class DistributedTokenDataset:
    def __init__(self, directory, seq_len, local_batch, processes, rank, vocab_size, manifest_sha256=None):
        if min(seq_len, local_batch, processes, vocab_size) < 1 or not 0 <= rank < processes:
            raise ValueError("Invalid dataset geometry")
        self.seq_len = seq_len
        self.local_batch = local_batch
        self.processes = processes
        self.rank = rank
        self.vocab_size = vocab_size
        self.arrays, self.ends, manifest = [], [], []
        root = Path(directory)
        total = 0
        self.tokenizer_sha256 = None
        self.manifest_sha256 = manifest_sha256
        expected = None
        paths = sorted(root.rglob("*.npy"))
        if manifest_sha256 is not None:
            marker = root / "dataset-manifest.json"
            if marker.is_symlink() or not marker.is_file():
                raise ValueError("Missing pinned dataset manifest")
            payload = marker.read_bytes()
            if hashlib.sha256(payload).hexdigest() != manifest_sha256:
                raise ValueError("Dataset manifest digest mismatch")
            doc = json.loads(payload)
            if doc["schema_version"] != "1.0" or doc["model_vocab_size"] != vocab_size or not 11 <= doc["vocab_size"] <= vocab_size:
                raise ValueError("Manifest vocabulary mismatch")
            if not re.fullmatch(r"[a-f0-9]{64}", doc["tokenizer_sha256"]):
                raise ValueError("Invalid declared encoding digest")
            expected = {}
            for i, entry in enumerate(doc["shards"]):
                name = f"shard_{i:05d}.npy"
                if entry["name"] != name:
                    raise ValueError("Noncanonical shard name")
                expected[name] = entry
            if [str(p.relative_to(root)) for p in paths] != list(expected):
                raise ValueError("Dataset inventory mismatch")
            if sum(e["tokens"] for e in expected.values()) != doc["total_tokens"]:
                raise ValueError("Manifest token count mismatch")
            self.tokenizer_sha256 = doc["tokenizer_sha256"]
        for path in paths:
            if expected is not None and (path.is_symlink() or not path.is_file()):
                raise ValueError("Invalid managed shard file")
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 1 or arr.dtype.kind not in "iu":
                raise ValueError(f"Expected a one-dimensional integer token shard: {path}")
            count = max(0, (len(arr) - 1) // seq_len)
            if not count and expected is None:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if expected is not None:
                entry = expected[path.name]
                if digest.hexdigest() != entry["sha256"] or len(arr) != entry["tokens"] or path.stat().st_size != entry["size_bytes"] or arr.dtype != np.dtype("int32"):
                    raise ValueError("Managed shard integrity mismatch")
            if not count:
                continue
            manifest.append((str(path.relative_to(root)), digest.hexdigest()))
            total += count
            self.arrays.append(arr)
            self.ends.append(total)
        self.global_batch = local_batch * processes
        self.batches = total // self.global_batch
        if not self.batches:
            raise ValueError("Dataset cannot fill one global batch")
        self.fingerprint = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()

    def batch(self, micro_step):
        if micro_step < 0:
            raise ValueError("Negative dataset cursor")
        start = (micro_step % self.batches) * self.global_batch + self.rank * self.local_batch
        rows = []
        for index in range(start, start + self.local_batch):
            shard = bisect.bisect_right(self.ends, index)
            offset = (index - (self.ends[shard - 1] if shard else 0)) * self.seq_len
            row = self.arrays[shard][offset:offset + self.seq_len + 1]
            if np.any(row < 0) or np.any(row >= self.vocab_size):
                raise ValueError("Token outside model vocabulary")
            rows.append(row.astype(np.int32))
        tokens = np.stack(rows)
        return tokens[:, :-1], tokens[:, 1:]

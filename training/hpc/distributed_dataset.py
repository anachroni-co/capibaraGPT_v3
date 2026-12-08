"""Deterministic, indexable offline batches over immutable token shards."""
import bisect
import hashlib
import json
from pathlib import Path
import numpy as np


class DistributedTokenDataset:
    def __init__(self, directory, seq_len, local_batch, processes, rank, vocab_size):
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
        for path in sorted(root.rglob("*.npy")):
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 1 or arr.dtype.kind not in "iu":
                raise ValueError(f"Expected a one-dimensional integer token shard: {path}")
            count = max(0, (len(arr) - 1) // seq_len)
            if not count:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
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

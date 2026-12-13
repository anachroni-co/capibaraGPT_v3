"""Validated, offline-only experiment specification."""
from dataclasses import dataclass, fields
import json
import math
import re
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_dir: str
    checkpoint_dir: str
    preset: str = "small"
    seq_len: int = 128
    batch_per_device: int = 1
    accumulation: int = 1
    max_steps: int = 100
    save_every: int = 20
    seed: int = 42
    learning_rate: float = 0.0001
    precision: str = "bf16"
    platform: str = "gpu"
    devices_per_node: int = 4
    restore_checkpoint: str | None = None
    dataset_manifest_sha256: str | None = None

    def __post_init__(self):
        if self.preset not in {"small", "medium", "large"}:
            raise ValueError("Unsupported native model preset")
        if self.precision not in {"bf16", "fp32"} or self.platform not in {"gpu", "cpu"}:
            raise ValueError("Unsupported precision or platform")
        for name in ("seq_len", "batch_per_device", "accumulation", "max_steps",
                     "save_every", "devices_per_node"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid learning rate")
        for value in (self.dataset_dir, self.checkpoint_dir):
            if not isinstance(value, str) or not Path(value).is_absolute() or "://" in value:
                raise ValueError("Use absolute local/shared filesystem paths")

        if self.dataset_manifest_sha256 is not None and (not isinstance(self.dataset_manifest_sha256,str) or not re.fullmatch(r'[a-f0-9]{64}',self.dataset_manifest_sha256)):
            raise ValueError('Invalid dataset manifest digest')

        if self.restore_checkpoint is not None:
            if not isinstance(self.restore_checkpoint, str):
                raise ValueError("Restore checkpoint must be a path")
            source = Path(self.restore_checkpoint)
            target = Path(self.checkpoint_dir)
            if not source.is_absolute() or ".." in source.parts or not source.name.startswith("step-") or len(source.name) != 17 or not source.name[5:].isascii() or not source.name[5:].isdigit() or int(source.name[5:]) < 1:
                raise ValueError("Restore requires a pinned absolute step checkpoint")
            if source == target or target in source.parents or source in target.parents:
                raise ValueError("Restore source and output must be separate")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

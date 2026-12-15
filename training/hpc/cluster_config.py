"""Server-side MareNostrum allocation profile (never accept from web clients)."""
from dataclasses import dataclass
import re
from pathlib import PurePosixPath


@dataclass(frozen=True)
class ClusterConfig:
    account: str
    partition: str
    qos: str
    repository: str
    python: str
    experiment_root: str
    max_nodes: int
    max_minutes: int
    cpus_per_node: int
    memory_gb: int
    total_gpu_minutes: int | None = None

    reservation: str | None = None

    def __post_init__(self):
        if self.reservation is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.reservation):
            raise ValueError("Invalid reservation identifier")
        for value in (self.account, self.partition, self.qos):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
                raise ValueError("Explicit site allocation identifiers required")
        for value in (self.repository, self.python, self.experiment_root):
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", value) or ".." in PurePosixPath(value).parts:
                raise ValueError("Use safe absolute deployment paths")
        if self.total_gpu_minutes is not None and (type(self.total_gpu_minutes) is not int or self.total_gpu_minutes < 1):
            raise ValueError('Invalid cumulative GPU budget')
        for value in (self.max_nodes, self.max_minutes, self.cpus_per_node, self.memory_gb):
            if type(value) is not int or value < 1:
                raise ValueError("Positive resource limits required")

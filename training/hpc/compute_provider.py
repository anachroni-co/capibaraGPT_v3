"""Framework-independent control-plane contract for training jobs.

Providers must not infer success from disappearance from a scheduler queue.
Submission errors with uncertain outcomes must be reconciled before retry.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class JobState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    PREEMPTED = "PREEMPTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class JobRef:
    provider: str
    scheduler_id: str


@dataclass(frozen=True)
class JobStatus:
    ref: JobRef
    state: JobState
    raw_state: str
    exit_code: str | None = None


class ComputeProvider(Protocol):
    """Server-side provider; credentials and paths are deployment configuration."""

    def submit(self, experiment_id: str) -> JobRef: ...
    def status(self, ref: JobRef) -> JobStatus: ...
    def cancel(self, ref: JobRef) -> None: ...

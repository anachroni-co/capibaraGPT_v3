"""Strict scientific export schema. No arbitrary metadata or filesystem paths."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from services.training.schemas import ExperimentRequest


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class SourceEvidence(Evidence):
    source_sha: str = Field(pattern=r"^[a-f0-9]{40}$")
    dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    runtime_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Metric(Evidence):
    step: int = Field(ge=1)
    loss: float = Field(ge=0)
    tokens: int = Field(ge=1)
    tokens_per_second: float = Field(gt=0)


class Checkpoint(Evidence):
    step: int = Field(ge=1)
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    metadata_present: bool
    restore_verified: bool = False


class Accounting(Evidence):
    elapsed_seconds: int = Field(ge=0)
    allocated_gpus: int | None = Field(default=None, ge=0)
    allocated_gpu_hours: float | None = Field(default=None, ge=0)


class Attempt(Evidence):
    number: int = Field(ge=1)
    state: Literal["PREPARED","SUBMITTING","SUBMITTED","PENDING","RUNNING",
                   "UNKNOWN","COMPLETED","FAILED","CANCELLED","TIMEOUT","PREEMPTED"]
    job_id: str | None = Field(default=None, pattern=r"^[1-9][0-9]{0,31}$")
    parent_number: int | None = Field(default=None, ge=1)
    checkpoint_step: int | None = Field(default=None, ge=1)


class Manifest(Evidence):
    schema_version: Literal["1.0"] = "1.0"
    experiment_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    provider: Literal["marenostrum5","google_tpu","local_cpu"]
    specification: ExperimentRequest
    attempts: list[Attempt] = Field(max_length=100)
    source: SourceEvidence | None = None
    provenance_status: Literal["unverified"] = "unverified"
    snapshot_scope: Literal["control_plane_only"] = "control_plane_only"

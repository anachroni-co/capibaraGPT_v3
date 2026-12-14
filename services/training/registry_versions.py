"""Versioned publication validation; v1 canonical bytes remain unchanged."""
from typing import Literal
from pydantic import Field, model_validator
from .registry_schema import Evidence, Manifest, Metric, Checkpoint, Accounting
from .runtime_schema import RuntimeObservation, Hex64
from training.hpc.runtime_provenance import digest


class AttemptEvidence(Evidence):
    attempt: int = Field(ge=1)
    job_id: str = Field(pattern=r"^[1-9][0-9]{0,31}$")
    runtime: RuntimeObservation | None = None
    runtime_sha256: str | None = Field(default=None, pattern=Hex64)
    metrics: list[Metric] | None = Field(default=None,max_length=500)
    checkpoints: list[Checkpoint] | None = Field(default=None,max_length=100)
    accounting: Accounting | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.runtime is None) != (self.runtime_sha256 is None):
            raise ValueError("Incomplete runtime observation")
        if self.runtime is not None and digest(self.runtime.model_dump(mode="json",by_alias=True)) != self.runtime_sha256:
            raise ValueError("Runtime observation digest mismatch")
        if self.metrics is not None:
            steps=[m.step for m in self.metrics]
            if steps!=sorted(set(steps)):
                raise ValueError("Metrics must be ordered and unique")
        if self.checkpoints is not None:
            steps=[c.step for c in self.checkpoints]
            if steps!=sorted(set(steps),reverse=True):
                raise ValueError("Checkpoint inventory must be descending and unique")
            if any(c.restore_verified or c.sha256 is not None for c in self.checkpoints):
                raise ValueError("Inventory cannot certify checkpoint integrity")
        if self.accounting is not None:
            a=self.accounting
            expected=None if a.allocated_gpus is None else a.elapsed_seconds*a.allocated_gpus/3600
            if a.allocated_gpu_hours!=expected:
                raise ValueError("Inconsistent allocation accounting")
        return self


class ManifestV2(Manifest):
    schema_version: Literal["2.0"] = "2.0"
    snapshot_scope: Literal["bounded_attempt_observations"] = "bounded_attempt_observations"
    observations: list[AttemptEvidence] = Field(max_length=100)

    @model_validator(mode="after")
    def bind_attempts(self):
        jobs={a.number:a.job_id for a in self.attempts}
        numbers=[o.attempt for o in self.observations]
        if numbers!=sorted(set(numbers)):
            raise ValueError("Duplicate or unordered observations")
        for o in self.observations:
            if jobs.get(o.attempt)!=o.job_id:
                raise ValueError("Observation does not match attempt")
            if o.runtime is not None:
                if o.runtime.schema_version=="1.1" and o.runtime.dataset_manifest_sha256!=self.specification.dataset_id:
                    raise ValueError("Runtime dataset manifest mismatch")
                actual=o.runtime.specification.model_dump()
                expected=self.specification.model_dump(exclude={"dataset_id","nodes","minutes"})
                if any(actual[k]!=v for k,v in expected.items()):
                    raise ValueError("Runtime specification mismatch")
                if self.provider=="marenostrum5" and (actual["platform"]!="gpu" or actual["devices_per_node"]!=4 or o.runtime.runtime.process_count!=self.specification.nodes):
                    raise ValueError("Runtime allocation mismatch")
        return self


def validate_manifest(value):
    if not isinstance(value,dict):
        raise ValueError("Manifest must be an object")
    if value.get("schema_version")=="1.0":
        return Manifest.model_validate(value)
    if value.get("schema_version")=="2.0":
        return ManifestV2.model_validate(value)
    raise ValueError("Unsupported manifest version")


def manifest_data(model):
    return model.model_dump(mode="json",by_alias=True)

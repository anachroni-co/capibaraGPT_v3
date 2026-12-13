"""Strict runtime evidence schema for native JAX HPC observations."""
from typing import Literal
from pydantic import Field, model_validator
from .registry_schema import Evidence
from training.hpc.runtime_provenance import digest

Hex64 = r"^[a-f0-9]{64}$"
Version = r"^[a-zA-Z0-9][a-zA-Z0-9.+!_-]{0,79}$"


class Source(Evidence):
    sha: str | None = Field(pattern=r"^[a-f0-9]{40}$")
    worktree_clean: bool | None


class Packages(Evidence):
    jax: str | None = Field(pattern=Version)
    jaxlib: str | None = Field(pattern=Version)
    flax: str | None = Field(pattern=Version)
    optax: str | None = Field(pattern=Version)
    numpy: str | None = Field(pattern=Version)
    orbax_checkpoint: str | None = Field(alias="orbax-checkpoint", pattern=Version)


class Runtime(Evidence):
    python: str = Field(pattern=Version)
    packages: Packages
    platform: Literal["cpu","gpu","tpu"]
    process_count: int = Field(ge=1)
    local_devices: int = Field(ge=1)
    global_devices: int = Field(ge=1)
    device_kinds: list[str] = Field(min_length=1,max_length=32)


class RunSpec(Evidence):
    preset: Literal["small","medium","large"]
    seq_len: int = Field(ge=1)
    batch_per_device: int = Field(ge=1)
    accumulation: int = Field(ge=1)
    max_steps: int = Field(ge=1)
    save_every: int = Field(ge=1)
    seed: int = Field(ge=0,lt=2**32)
    learning_rate: float = Field(gt=0)
    precision: Literal["bf16","fp32"]
    platform: Literal["cpu","gpu","tpu"]
    devices_per_node: int = Field(ge=1)


class RuntimeRecord(Evidence):
    schema_version: Literal["1.0"]
    source: Source
    dataset_sha256: str = Field(pattern=Hex64)
    dataset_digest_scope: Literal["selected_token_shards_v1"]
    tokenizer_sha256: str | None = Field(pattern=Hex64)
    runtime: Runtime
    runtime_sha256: str = Field(pattern=Hex64)
    specification: RunSpec
    model_config_sha256: str = Field(pattern=Hex64)
    provenance_status: Literal["runtime_observed_not_attested"]

    @model_validator(mode="after")
    def check_runtime(self):
        r=self.runtime
        if digest(r.model_dump(mode="json",by_alias=True)) != self.runtime_sha256:
            raise ValueError("Runtime digest mismatch")
        if r.global_devices != r.process_count*r.local_devices or r.local_devices != self.specification.devices_per_node or r.platform != self.specification.platform:
            raise ValueError("Runtime topology mismatch")
        import re
        if any(not re.fullmatch(r"[a-zA-Z0-9 ._+()-]{1,100}",k) for k in r.device_kinds):
            raise ValueError("Unexpected device kind")
        return self


class ManagedRuntimeRecord(RuntimeRecord):
    schema_version: Literal["1.1"]
    dataset_manifest_sha256: str = Field(pattern=Hex64)
    tokenizer_sha256: str = Field(pattern=Hex64)


RuntimeObservation = ManagedRuntimeRecord | RuntimeRecord


def validate_runtime_record(value):
    if isinstance(value,dict) and value.get("schema_version")=="1.1":
        return ManagedRuntimeRecord.model_validate(value)
    return RuntimeRecord.model_validate(value)

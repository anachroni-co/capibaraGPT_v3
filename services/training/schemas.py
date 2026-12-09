"""Public API accepts catalog IDs, never remote paths or SSH arguments."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    dataset_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    preset: Literal["small", "medium", "large"] = "small"
    seq_len: int = Field(default=128, ge=1, le=2048)
    batch_per_device: int = Field(default=1, ge=1, le=64)
    accumulation: int = Field(default=1, ge=1, le=128)
    max_steps: int = Field(default=100, ge=1, le=1000000)
    save_every: int = Field(default=20, ge=1)
    seed: int = Field(default=42, ge=0, lt=2**32)
    learning_rate: float = Field(default=0.0001, gt=0, le=1)
    precision: Literal["bf16", "fp32"] = "bf16"
    nodes: int = Field(default=1, ge=1)
    minutes: int = Field(default=30, ge=1)


class RecoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint_step: int = Field(ge=1, lt=10**12)

"""Build a read-only recovery plan; no scheduler submission side effects."""
from dataclasses import dataclass, replace
import re
from .compute_provider import JobState


@dataclass(frozen=True)
class RecoveryPlan:
    experiment_id: str
    attempt: int
    parent_attempt: int
    parent_job_id: str
    checkpoint_step: int
    gpu_minutes: int
    configuration: object


def build_recovery_plan(profile, experiment_id, cfg, allocation, *,
                        attempt, parent_attempt, parent_status, checkpoint_step):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", experiment_id):
        raise ValueError("Invalid experiment identifier")
    if type(attempt) is not int or type(parent_attempt) is not int or parent_attempt < 1 or attempt != parent_attempt + 1:
        raise ValueError("Recovery must follow the latest attempt")
    if parent_status.ref.provider != "marenostrum5" or not re.fullmatch(r"[1-9][0-9]*", parent_status.ref.scheduler_id):
        raise ValueError("Invalid parent scheduler receipt")
    if parent_status.state not in {JobState.FAILED, JobState.CANCELLED, JobState.TIMEOUT, JobState.PREEMPTED}:
        raise ValueError("Parent job must be interrupted")
    if type(checkpoint_step) is not int or not 1 <= checkpoint_step < cfg.max_steps or checkpoint_step >= 10**12:
        raise ValueError("Checkpoint must precede target steps")
    if cfg.platform != "gpu" or cfg.devices_per_node != 4:
        raise ValueError("Invalid MareNostrum GPU profile")
    if type(allocation.nodes) is not int or not 1 <= allocation.nodes <= profile.max_nodes:
        raise ValueError("Invalid node allocation")
    if type(allocation.minutes) is not int or not 1 <= allocation.minutes <= profile.max_minutes:
        raise ValueError("Invalid walltime allocation")
    root = f"{profile.experiment_root}/{experiment_id}"
    parent = root if parent_attempt == 1 else f"{root}/attempt-{parent_attempt:06d}"
    output = f"{root}/attempt-{attempt:06d}/checkpoints"
    # Always derive paths from the trusted deployment profile, never from clients.
    configuration = replace(cfg, checkpoint_dir=output,
        restore_checkpoint=f"{parent}/checkpoints/step-{checkpoint_step:012d}")
    return RecoveryPlan(experiment_id, attempt, parent_attempt,
        parent_status.ref.scheduler_id, checkpoint_step,
        allocation.nodes * cfg.devices_per_node * allocation.minutes, configuration)

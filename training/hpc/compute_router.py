"""Pure planning policy: no provisioning, execution or accelerator discovery."""
from dataclasses import dataclass
from enum import Enum


class Target(str, Enum):
    LOCAL_CPU = "local_cpu"
    MARENOSTRUM5 = "marenostrum5"
    GOOGLE_TPU = "google_tpu"


class Task(str, Enum):
    INGEST = "ingest"
    CLEAN = "clean"
    DEDUP_EXACT = "dedup_exact"
    TOKENIZE = "tokenize"
    SHARD = "shard"
    HASH = "hash"
    VALIDATE = "validate"
    UNIT_TEST = "unit_test"
    EMBEDDINGS = "embeddings"
    SEMANTIC_DEDUP = "semantic_dedup"
    PRETRAIN = "pretrain"
    FINETUNE = "finetune"
    LARGE_EVAL = "large_eval"
    QUANTIZE = "quantize"


CPU_TASKS = frozenset({Task.INGEST, Task.CLEAN, Task.DEDUP_EXACT, Task.TOKENIZE,
                       Task.SHARD, Task.HASH, Task.VALIDATE, Task.UNIT_TEST})


@dataclass(frozen=True)
class Capability:
    target: Target
    enabled: bool
    tasks: frozenset[Task]
    dataset_ids: frozenset[str]


@dataclass(frozen=True)
class RoutePlan:
    candidates: tuple[Target, ...]
    selected: Target | None
    requires_confirmation: bool
    reason: str


def plan_route(task: Task, dataset_id: str, capabilities: tuple[Capability, ...],
               *, preferred: Target | None = None) -> RoutePlan:
    """Fail closed on unknown task, unavailable data or unverified capability.
    A plan is never an authorization to run; budget/ownership gates are separate.
    No implicit fallback between remote targets or to laptop training.
    """
    if not isinstance(task, Task) or (preferred is not None and not isinstance(preferred, Target)):
        raise ValueError("Unknown task or execution target")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Dataset identifier required")
    if len({c.target for c in capabilities}) != len(capabilities):
        raise ValueError("Duplicate target capabilities")
    eligible = tuple(c.target for c in capabilities if c.enabled and task in c.tasks
                     and dataset_id in c.dataset_ids
                     and (c.target != Target.LOCAL_CPU or task in CPU_TASKS))
    if preferred is not None:
        if preferred not in eligible:
            return RoutePlan(eligible, None, False, "Requested target incompatible or unavailable")
        return RoutePlan(eligible, preferred, preferred != Target.LOCAL_CPU, "Explicit target; execution gates still required")
    if Target.LOCAL_CPU in eligible:
        return RoutePlan(eligible, Target.LOCAL_CPU, False, "CPU task with locally staged data")
    if len(eligible) == 1:
        return RoutePlan(eligible, eligible[0], True, "Single compatible remote target; confirmation required")
    return RoutePlan(eligible, None, bool(eligible), "Choose a compatible remote target" if eligible else "No compatible target with staged data")

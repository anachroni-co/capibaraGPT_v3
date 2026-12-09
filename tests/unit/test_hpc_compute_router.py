import pytest
from training.hpc.compute_router import Capability, Target, Task, plan_route

ALL = frozenset(Task)
DATA = frozenset({"corpus"})
CAPS = tuple(Capability(t, True, ALL, DATA) for t in Target)


@pytest.mark.parametrize("task", [Task.PRETRAIN, Task.FINETUNE, Task.EMBEDDINGS,
                                  Task.SEMANTIC_DEDUP, Task.LARGE_EVAL, Task.QUANTIZE])
def test_laptop_never_runs_accelerator_work(task):
    p = plan_route(task, "corpus", CAPS, preferred=Target.LOCAL_CPU)
    assert p.selected is None
    assert Target.LOCAL_CPU not in p.candidates
    assert plan_route(task, "corpus", CAPS).selected is None


def test_cpu_preferred_for_local_preprocessing():
    p = plan_route(Task.TOKENIZE, "corpus", CAPS)
    assert p.selected == Target.LOCAL_CPU
    assert not p.requires_confirmation


def test_remote_requires_confirmation_even_when_unique():
    p = plan_route(Task.PRETRAIN, "corpus", (CAPS[1],))
    assert p.selected == Target.MARENOSTRUM5
    assert p.requires_confirmation


def test_no_fallback_from_unavailable_tpu():
    p = plan_route(Task.PRETRAIN, "corpus", (CAPS[1],), preferred=Target.GOOGLE_TPU)
    assert p.selected is None


def test_missing_dataset_or_disabled_provider():
    assert plan_route(Task.PRETRAIN, "missing", CAPS).selected is None
    assert not plan_route(Task.PRETRAIN, "corpus", (Capability(Target.GOOGLE_TPU, False, ALL, DATA),)).candidates


def test_unknown_task_and_duplicate_capabilities():
    with pytest.raises(ValueError):
        plan_route("train", "corpus", CAPS)
    with pytest.raises(ValueError):
        plan_route(Task.HASH, "corpus", (CAPS[0], CAPS[0]))

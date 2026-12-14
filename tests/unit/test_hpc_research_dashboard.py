from services.training.research_dashboard import research_series,comparability


def row(dataset="a"*64,tokenizer="b"*64,steps=(1,2),nodes=2):
    exp={"id":"exp","specification":{"nodes":nodes,"seq_len":128}}
    attempt={"number":1,"job_id":"42"}
    evidence={"attempt":1,"job_id":"42","record":{"dataset_sha256":dataset,"tokenizer_sha256":tokenizer}}
    points=[{"step":i,"loss":2.0,"tokens_per_second":1000} for i in steps]
    return research_series(exp,attempt,points,evidence)


def test_estimated_cost():
    r=row()
    assert r["allocated_gpus"]==8
    assert r["estimated_gpu_hours_per_million_tokens"]==8*1_000_000/(1000*3600)


def test_missing_encoding_evidence_blocks_overlay():
    result=comparability([row(tokenizer=None),row(tokenizer=None)])
    assert not result["loss_overlay_allowed"]
    assert result["reason"]=="missing_dataset_or_tokenizer_evidence"


def test_distinct_dataset_blocks_overlay():
    assert not comparability([row(),row(dataset="c"*64)])["loss_overlay_allowed"]


def test_common_steps_required():
    assert not comparability([row(),row(steps=(3,4))])["loss_overlay_allowed"]
    assert comparability([row(),row(steps=(2,3))])["common_steps"]==[2]


def test_empty_series_no_cost():
    assert row(steps=())["estimated_gpu_hours_per_million_tokens"] is None

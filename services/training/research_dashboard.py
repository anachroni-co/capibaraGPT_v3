"""Research projections over bounded observations; no new persistent data."""
from statistics import median


def research_series(exp,attempt,points,evidence=None):
    spec=exp["specification"]
    devices=spec["nodes"]*4
    evidence=evidence if evidence and evidence["attempt"]==attempt["number"] and evidence["job_id"]==attempt["job_id"] else None
    record=evidence["record"] if evidence else {}
    rates=[p["tokens_per_second"] for p in points]
    rate=median(rates) if rates else None
    return {"id":exp["id"],"attempt":attempt["number"],"job_id":attempt["job_id"],
            "specification":spec,"dataset_sha256":record.get("dataset_sha256"),
            "tokenizer_sha256":record.get("tokenizer_sha256"),
            "points":points,"allocated_gpus":devices,
            "median_tokens_per_second":rate,
            "estimated_gpu_hours_per_million_tokens":devices*1_000_000/(rate*3600) if rate else None,
            "scope":"recent_training_window","runtime_observed":evidence is not None}


def comparability(rows):
    if len(rows)<2:
        return {"loss_overlay_allowed":False,"reason":"insufficient_series","common_steps":[]}
    datasets={r["dataset_sha256"] for r in rows}
    tokenizers={r["tokenizer_sha256"] for r in rows}
    contexts={r["specification"]["seq_len"] for r in rows}
    if None in datasets or None in tokenizers:
        return {"loss_overlay_allowed":False,"reason":"missing_dataset_or_tokenizer_evidence","common_steps":[]}
    if len(datasets)!=1 or len(tokenizers)!=1 or len(contexts)!=1:
        return {"loss_overlay_allowed":False,"reason":"different_data_tokenizer_or_context","common_steps":[]}
    steps=set.intersection(*(set(p["step"] for p in r["points"]) for r in rows))
    if not steps:
        return {"loss_overlay_allowed":False,"reason":"no_common_observed_steps","common_steps":[]}
    return {"loss_overlay_allowed":True,"reason":"matching_observed_data_and_context","common_steps":sorted(steps)}

"""Deterministic sanitized control-plane export; no network or GPU access."""
import hashlib
import json
from .registry_schema import Manifest, Attempt, SourceEvidence
from .schemas import ExperimentRequest


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def export_manifest(experiment, attempts, provider, source=None):
    spec = ExperimentRequest.model_validate(experiment["specification"])
    rows = []
    for row in attempts:
        if row["experiment_id"] != experiment["id"]:
            raise ValueError("Attempt belongs to another experiment")
        if ExperimentRequest.model_validate(row["specification"]) != spec:
            raise ValueError("Attempt specification differs from experiment")
        item = Attempt.model_validate({key: row.get(key) for key in
            ("number","state","job_id","parent_number","checkpoint_step")})
        if item.number != len(rows)+1:
            raise ValueError("Non-contiguous attempts")
        if item.number == 1:
            if item.parent_number is not None or item.checkpoint_step is not None:
                raise ValueError("Initial attempt has a parent")
        elif item.parent_number != item.number-1 or item.checkpoint_step is None or item.checkpoint_step >= spec.max_steps:
            raise ValueError("Invalid recovery lineage")
        rows.append(item)
    manifest = Manifest(experiment_id=experiment["id"], provider=provider,
        specification=spec, attempts=rows,
        source=SourceEvidence.model_validate(source) if source is not None else None)
    data = manifest.model_dump(mode="json")
    return {"manifest":data,"sha256":hashlib.sha256(canonical_bytes(data)).hexdigest()}

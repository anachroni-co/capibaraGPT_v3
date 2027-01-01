"""Read-only local scan profile lookup; never schedules or changes an experiment."""
import re

from scan_profiles.catalog import read_json, validate_target
from training.hpc.runtime_provenance import digest
from .runtime_schema import validate_runtime_record

MAX_LOOKUP_BYTES = 32 * 1024
MAX_TARGET_BYTES = 16 * 1024


def parse_lookup_request(raw):
    if len(raw) > MAX_LOOKUP_BYTES:
        raise ValueError("Lookup request too large")
    body = read_json(raw)
    if not isinstance(body, dict) or set(body) != {"target_json", "attempt"}:
        raise ValueError("Expected target JSON and optional attempt identity")
    text = body["target_json"]
    if not isinstance(text, str) or not text:
        raise ValueError("Target JSON required")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_TARGET_BYTES:
        raise ValueError("Target JSON too large")
    target = read_json(encoded)
    validate_target(target)
    binding = body["attempt"]
    if binding is not None:
        if (not isinstance(binding, dict) or set(binding) != {"experiment_id", "number"}
                or not isinstance(binding["experiment_id"], str)
                or not re.fullmatch(r"[a-f0-9]{32}", binding["experiment_id"])
                or type(binding["number"]) is not int or not 1 <= binding["number"] <= 2**31 - 1):
            raise ValueError("Invalid attempt identity")
    return target, binding


def compare_attempt(target, binding, store, runtime_evidence):
    """Compare only facts recorded in the existing attempt provenance.

    Even a matching subset cannot establish the exact driver/configuration,
    loaded libtpu or operation dimensions required by a profile key.
    """
    attempts = store.attempts(binding["experiment_id"])
    selected = next((a for a in attempts if a["number"] == binding["number"]), None)
    if selected is None or not selected["job_id"]:
        return {"status": "blocked", "reasons": ["no_confirmed_attempt"], "observation_sha256": None}
    observations = [] if runtime_evidence is None else [
        row for row in runtime_evidence.list(binding["experiment_id"])
        if row["attempt"] == binding["number"]]
    if not observations:
        return {"status": "blocked", "reasons": ["no_runtime_observation"], "observation_sha256": None}
    if len(observations) != 1 or observations[0]["job_id"] != selected["job_id"]:
        raise ValueError("Attempt observation identity mismatch")
    obs = observations[0]
    record = validate_runtime_record(obs["record"]).model_dump(mode="json", by_alias=True)
    if digest(record) != obs["sha256"]:
        raise ValueError("Attempt observation digest mismatch")
    source, runtime, spec = record["source"], record["runtime"], record["specification"]
    env, key = target["environment"], target["key"]
    reasons = []
    expected_topology = (env["process_count"], env["device_count"], env["device_count"])
    if (runtime["process_count"], runtime["local_devices"], runtime["global_devices"]) != expected_topology:
        reasons.append("topology_mismatch")
    if runtime["platform"] != env["platform"] or runtime["device_kinds"] != [env["device_kind"]]:
        reasons.append("accelerator_mismatch")
    if source["worktree_clean"] is not True or source["sha"] != env["revision"]:
        reasons.append("source_mismatch")
    if any(runtime["packages"][name] != env["versions"][name] for name in ("jax", "jaxlib")):
        reasons.append("compiler_mismatch")
    if (spec["batch_per_device"] != key["batch"] or spec["seq_len"] != key["length"]
            or {"bf16": "bfloat16", "fp32": "float32"}[spec["precision"]] != key["dtype"]):
        reasons.append("workload_mismatch")
    # RuntimeRecord v1/v1.1 cannot identify driver/flags/libtpu, ordered devices or scan D/N.
    # No positive attempt-level recommendation is possible on partial evidence.
    if not reasons:
        reasons.append("exact_runtime_and_scan_shape_not_observed")
    return {"status": "blocked", "reasons": reasons, "observation_sha256": obs["sha256"]}


def lookup_scan_profile(catalog, target, binding, store, runtime_evidence):
    validate_target(target)
    context = {"status": "standalone", "reasons": [], "observation_sha256": None}
    if binding is not None:
        context = compare_attempt(target, binding, store, runtime_evidence)
    # A blocked attempt never receives even a fallback recommendation.
    recommendation = catalog.recommend(target) if context["status"] == "standalone" else None
    return {"target": target, "attempt": binding, "compatibility": context,
            "recommendation": recommendation, "experimental": True,
            "runtime_verified": False, "runtime_modified": False,
            "submission_authorized": False, "physical_peak_memory_bytes": None}

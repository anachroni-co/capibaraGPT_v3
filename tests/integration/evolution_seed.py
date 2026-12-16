"""Synthetic, explicitly CI-only Evolution data for actual LiveView HTTP tests."""
import json
import os

from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_journal import EvidenceJournal
from services.training.evolution_monitor import EvolutionMonitor
from services.training.schemas import ExperimentRequest


def seed_evolution(store, runtime_store, provider):
    if os.environ.get("CAPIBARA_CI_SIMULATED") != "1" or os.environ.get("CAPIBARA_CI_EVOLUTION_ONLY") != "1":
        raise RuntimeError("Simulated Evolution fixture only")
    spec = ExperimentRequest(dataset_id="d" * 64).model_dump()
    experiment = store.create(spec)["id"]
    store.claim(experiment)
    job = provider.submit(experiment)
    store.submitted(experiment, job.scheduler_id)
    runtime = {"python": "3.11.5", "packages": {k: None for k in
               ("jax", "jaxlib", "flax", "optax", "numpy", "orbax-checkpoint")},
               "platform": "gpu", "process_count": 1, "local_devices": 4,
               "global_devices": 4, "device_kinds": ["simulated GPU"]}
    record = {"schema_version": "1.1", "source": {"sha": "c" * 40, "worktree_clean": True},
              "dataset_sha256": "1" * 64, "dataset_digest_scope": "selected_token_shards_v1",
              "dataset_manifest_sha256": spec["dataset_id"], "tokenizer_sha256": "b" * 64,
              "runtime": runtime, "runtime_sha256": e.digest(runtime),
              "specification": dict({k: v for k, v in spec.items() if k not in ("dataset_id", "nodes", "minutes")},
                                    platform="gpu", devices_per_node=4),
              "model_config_sha256": "a" * 64, "provenance_status": "runtime_observed_not_attested"}
    runtime_store.ingest(experiment, 1, job.scheduler_id, json.dumps(
        {"kind": "runtime_provenance", "record": record, "sha256": e.digest(record)}))
    protocol = {"version": 1, "benchmark": "1" * 64, "evaluator": "2" * 64, "hardware": "3" * 64,
                "objectives": {"math": {"minimum": 50, "weight": 1},
                               "code": {"minimum": 50, "weight": 1}}}
    monitor = EvolutionMonitor(store, runtime_store, {"evaluation": {
        "spec": protocol, "target": "marenostrum5", "max_minutes": 10, "devices": 4}})
    catalog = ArtifactCatalog(store.path)
    root = None
    markers = []
    for value, step, purpose in (("4", 20, "general"), ("5", 40, "math"), ("6", 60, "code")):
        descriptor = {"version": 1, "experiment": experiment, "attempt": 1, "step": step,
                      "artifact": value * 64, "architecture": "transformer-mamba", "parameters": 300_000_000,
                      "config": "a" * 64, "tokenizer": "b" * 64, "tensors": "f" * 64,
                      "dataset": "d" * 64, "source": "c" * 40, "kind": "full_state",
                      "purposes": [purpose], "parents": [root] if root else [], "operation": "train"}
        catalog.register(descriptor["artifact"], 1, "local", "/synthetic/" + value)
        monitor.reviewed.stage(descriptor)
        markers.insert(0, {"step": step, "metadata_present": True, "restore_verified": False})
        result = monitor.observe(experiment, job, markers)
        if root is None:
            root = result["registered"][0]
    provider.checkpoint_rows = markers
    journal = EvidenceJournal(store.path)
    for node in monitor.registry.inventory()[0]:
        if node["step"] == 20:
            continue
        ident = e.checkpoint(node)
        request = e.request(ident, node, protocol, "marenostrum5", 10, 4)
        scores = {"math": 95, "code": 70} if node["step"] == 40 else {"math": 75, "code": 98}
        bundle = {"request": request,
                  "report": {"version": 1, "request": e.digest(request), "checkpoint": ident,
                             "artifact": node["artifact"], "protocol": e.protocol(protocol),
                             "target": "marenostrum5", "job_id": str(node["step"]),
                             "integrity_ok": True, "finite_ok": True, "regression_ok": True, "scores": scores},
                  "restore": {"version": 1, "artifact": node["artifact"], "step": node["step"],
                              "byte_integrity_verified": True, "restore_verified": True, "finite_verified": False},
                  "numeric": {"version": 1, "artifact": node["artifact"], "schema": node["tensors"],
                              "elements": 3, "profiles": {"p": {"elements": 3, "nan": 0, "inf": 0,
                                                                "zeros": 1, "min": -1, "max": 1}},
                              "finite_verified": True}}
        digest, _ = journal.receive(bundle)
        journal.decide(digest, "approve", actor="ci-simulation", reason="synthetic test evidence only")
    return monitor

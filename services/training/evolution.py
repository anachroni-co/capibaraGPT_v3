"""Pure, metadata-only scientific selection; no model loads or remote side effects."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from itertools import combinations

CATEGORIES = frozenset(("general", "math", "code", "science", "language",
                        "epistemic", "memory", "architecture", "efficiency", "composite"))
METHODS = frozenset(("train", "resume", "slerp", "ties", "dare", "lora", "moe", "distill"))
REMOTE = frozenset(("marenostrum5", "google_tpu"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def hex_id(value, size=64):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{%d}" % size, value),
            "Invalid content identity")


def fields(value, expected):
    require(type(value) is dict and set(value) == set(expected.split()), "Unexpected schema fields")


def positive(value):
    require(type(value) is int and value > 0, "Expected positive integer")


def number(value, lower, upper):
    require(type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper,
            "Metric outside finite bounds")


def checkpoint(record):
    fields(record, "version snapshot experiment attempt step artifact architecture parameters "
           "config tokenizer tensors dataset source kind purposes parents operation")
    require(type(record["version"]) is int and record["version"] == 1, "Unsupported version")
    for key in ("snapshot", "artifact", "config", "tokenizer", "tensors", "dataset"):
        hex_id(record[key])
    hex_id(record["experiment"], 32)
    hex_id(record["source"], 40)
    for key in ("attempt", "step", "parameters"):
        positive(record[key])
    require(type(record["architecture"]) is str and
            re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", record["architecture"]), "Invalid architecture")
    require(record["kind"] in ("weights", "full_state", "adapter"), "Invalid artifact kind")
    purposes = record["purposes"]
    require(type(purposes) is list and purposes and
            all(type(p) is str and p in CATEGORIES for p in purposes) and
            purposes == sorted(set(purposes)), "Invalid declared purposes")
    parents = record["parents"]
    require(type(parents) is list and len(parents) <= 16, "Invalid parents")
    for parent in parents:
        hex_id(parent)
    require(len(set(parents)) == len(parents), "Duplicate parents")
    op = record["operation"]
    require(type(op) is str and op in METHODS, "Invalid operation")
    require((op == "train" and len(parents) <= 1) or
            (op == "resume" and len(parents) == 1) or
            (op == "slerp" and len(parents) == 2) or
            (op in METHODS - {"train", "resume", "slerp"} and len(parents) >= 2),
            "Invalid operation arity")
    return digest(record)


def from_snapshot(record, manifest):
    """Call after existing registry_reader validation; bind exact observed inventory."""
    ident = checkpoint(record)
    require(digest(manifest) == record["snapshot"] and manifest["experiment_id"] == record["experiment"],
            "Snapshot mismatch")
    require(manifest["schema_version"] == "2.0", "Inventory snapshot v2 required")
    require(manifest["specification"]["dataset_id"] == record["dataset"], "Dataset mismatch")
    attempts = [a for a in manifest["observations"] if a["attempt"] == record["attempt"]]
    require(len(attempts) == 1, "Unknown attempt")
    attempt = attempts[0]
    require(any(c["step"] == record["step"] and c["metadata_present"]
                for c in (attempt["checkpoints"] or [])), "Checkpoint not observed")
    runtime = attempt["runtime"]
    require(runtime is not None and runtime["schema_version"] == "1.1", "Managed runtime evidence missing")
    require(runtime["dataset_manifest_sha256"] == record["dataset"] and
            runtime["tokenizer_sha256"] == record["tokenizer"] and
            runtime["model_config_sha256"] == record["config"] and
            runtime["source"]["sha"] == record["source"], "Runtime identity mismatch")
    # Runtime/config evidence is checked separately by the trusted evaluator.
    return ident


def lineage(records):
    """Build derived DAG from immutable descriptors; missing ancestry fails closed."""
    require(type(records) is list and len(records) <= 2000, "Invalid registry batch")
    nodes = {}
    artifacts = set()
    observations = set()
    for record in records:
        ident = checkpoint(record)
        require(ident not in nodes, "Duplicate checkpoint")
        require(record["artifact"] not in artifacts, "Duplicate artifact identity")
        observation = (record["experiment"], record["attempt"], record["step"], record["kind"])
        require(observation not in observations, "Conflicting checkpoint observation")
        artifacts.add(record["artifact"])
        observations.add(observation)
        nodes[ident] = record
    roots = {}
    visiting = set()

    def visit(ident):
        require(ident in nodes, "Unknown parent")
        require(ident not in visiting, "Lineage cycle")
        if ident in roots:
            return roots[ident]
        visiting.add(ident)
        node = nodes[ident]
        parents = node["parents"]
        ancestor = frozenset().union(*(visit(p) for p in parents)) if parents else frozenset({ident})
        if node["operation"] == "resume":
            parent = nodes[parents[0]]
            require(parent["kind"] == "full_state" and node["kind"] == "full_state" and
                    all(parent[k] == node[k] for k in ("config", "tokenizer", "tensors", "dataset")) and
                    node["step"] > parent["step"], "Invalid resume ancestry")
        roots[ident] = ancestor
        visiting.remove(ident)
        return ancestor

    for ident in nodes:
        visit(ident)
    return nodes, roots


def protocol(value):
    fields(value, "version benchmark evaluator hardware objectives")
    require(type(value["version"]) is int and value["version"] == 1, "Unsupported protocol")
    for key in ("benchmark", "evaluator", "hardware"):
        hex_id(value[key])
    objectives = value["objectives"]
    require(type(objectives) is dict and objectives and set(objectives) <= CATEGORIES,
            "Invalid protocol objectives")
    for spec in objectives.values():
        fields(spec, "minimum weight")
        number(spec["minimum"], 0, 100)
        number(spec["weight"], 0.000001, 100)
    return digest(value)


def request(ident, record, spec, target, max_minutes, devices):
    """Portable request only; never authorizes or reserves accelerator resources."""
    require(checkpoint(record) == ident, "Checkpoint mismatch")
    require(type(target) is str and target in REMOTE, "Unsupported evaluation target")
    positive(max_minutes)
    positive(devices)
    require(max_minutes <= 1440 and devices <= 1024, "Request outside planning bounds")
    return {"version": 1, "checkpoint": ident, "artifact": record["artifact"],
            "protocol": protocol(spec), "target": target, "max_minutes": max_minutes,
            "devices": devices, "accelerator_minutes": max_minutes * devices}


def validate_request(job, ident, record, spec):
    fields(job, "version checkpoint artifact protocol target max_minutes devices accelerator_minutes")
    require(job == request(ident, record, spec, job["target"], job["max_minutes"], job["devices"])
            and type(job["version"]) is int and type(job["accelerator_minutes"]) is int,
            "Request identity mismatch")


def evaluate(ident, node, spec, job, report, trusted_digests):
    """A pinned report is operator-approved evidence, not proof by self-assertion."""
    validate_request(job, ident, node, spec)
    fields(report, "version request checkpoint artifact protocol target job_id "
           "integrity_ok finite_ok regression_ok scores")
    require(type(report["version"]) is int and report["version"] == 1, "Unsupported report")
    require(report["request"] == digest(job) and report["checkpoint"] == ident and
            report["artifact"] == node["artifact"] and report["protocol"] == protocol(spec) and
            report["target"] == job["target"], "Report identity mismatch")
    require(type(report["job_id"]) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", report["job_id"]),
            "Missing evaluation receipt")
    require(digest(report) in trusted_digests, "Report not independently approved")
    for key in ("integrity_ok", "finite_ok", "regression_ok"):
        require(type(report[key]) is bool, "Invalid gate")
    scores = report["scores"]
    require(type(scores) is dict and set(scores) == set(spec["objectives"]), "Incomplete profile")
    for score in scores.values():
        number(score, 0, 100)
    eligible = (report["integrity_ok"] and report["finite_ok"] and report["regression_ok"] and
                all(scores[k] >= obj["minimum"] for k, obj in spec["objectives"].items()))
    total = sum(v["weight"] for v in spec["objectives"].values())
    cqs = sum(scores[k] * v["weight"] for k, v in spec["objectives"].items()) / total
    return {"eligible": eligible, "scores": dict(scores), "cqs": cqs, "target": job["target"]}


def dominates(a, b):
    require(set(a) == set(b) and bool(a), "Incomparable objectives")
    return all(a[k] >= b[k] for k in a) and any(a[k] > b[k] for k in a)


def compatible(a, b, roots_a, roots_b):
    """Conservative metadata preflight, not authorization or tensor verification."""
    return (len(roots_a) == 1 and roots_a == roots_b and
            a["kind"] in ("weights", "full_state") and b["kind"] in ("weights", "full_state") and
            all(a[k] == b[k] for k in ("architecture", "parameters", "config", "tokenizer", "tensors")))


def selection(records, spec, evidence, trusted_digests, snapshots):
    """Derive champions per cohort; never persist or promote a model implicitly."""
    nodes, roots = lineage(records)
    protocol(spec)
    for node in nodes.values():
        require(node["snapshot"] in snapshots, "Missing existing registry snapshot")
        from_snapshot(node, snapshots[node["snapshot"]])
    cohorts = defaultdict(dict)
    rejected = {}
    for ident, entry in evidence.items():
        require(ident in nodes, "Unknown evaluated checkpoint")
        fields(entry, "request report")
        result = evaluate(ident, nodes[ident], spec, entry["request"], entry["report"], trusted_digests)
        if not result["eligible"]:
            report = entry["report"]
            reasons = [key for key in ("integrity_ok", "finite_ok", "regression_ok") if not report[key]]
            reasons.extend("minimum:" + k for k in sorted(spec["objectives"])
                           if result["scores"][k] < spec["objectives"][k]["minimum"])
            rejected[ident] = {"reasons": reasons, "report": digest(report)}
        if result["eligible"]:
            n = nodes[ident]
            cohort = (n["architecture"], n["parameters"], n["config"], n["tokenizer"],
                      n["tensors"], tuple(sorted(roots[ident])), result["target"], n["kind"])
            cohorts[cohort][ident] = result
    output = []
    for cohort, results in sorted(cohorts.items()):
        ids = sorted(results)
        champions = {k: min(ids, key=lambda i: (-results[i]["scores"][k], i))
                     for k in spec["objectives"]}
        pareto = [i for i in ids if not any(dominates(results[j]["scores"], results[i]["scores"])
                                           for j in ids if i != j)]
        candidates = []
        for a, b in combinations(sorted(set(champions.values()) | set(pareto)), 2):
            x, y = results[a]["scores"], results[b]["scores"]
            if (any(x[k] > y[k] for k in x) and any(y[k] > x[k] for k in x)
                    and compatible(nodes[a], nodes[b], roots[a], roots[b])):
                candidates.append({"parents": [a, b], "methods": ["slerp", "ties", "dare"],
                                   "status": "metadata_candidate_only"})
        output.append({"cohort": cohort, "champions": champions, "pareto": pareto,
                       "profiles": results, "candidates": candidates})
    return {"protocol": protocol(spec), "cohorts": output,
            "rejected": rejected,
            "unevaluated": sorted(set(nodes) - set(evidence))}

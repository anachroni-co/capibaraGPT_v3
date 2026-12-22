"""Reconcile bounded, already validated snapshots with trusted artifact descriptors."""
from services.training import evolution as e


def reconcile(registry, snapshot, descriptors, *, evaluation=None):
    """One explicit monitor tick; no filesystem discovery or remote calls.

    descriptors maps (attempt, step) to a list of trusted descriptors.
    Missing descriptors remain pending; snapshot changes alone never create
    a second identity. Each registration/plan is independently replayable.
    """
    e.require(snapshot["schema_version"] == "2.0", "Inventory snapshot v2 required")
    e.hex_id(snapshot["experiment_id"], 32)
    snap_id = e.digest(snapshot)
    records, _ = registry.inventory()
    known = {(r["experiment"], r["attempt"], r["step"], r["kind"]): r for r in records}
    observed = set()
    for attempt in snapshot["observations"]:
        e.positive(attempt["attempt"])
        for marker in attempt["checkpoints"] or []:
            if marker["metadata_present"] is True:
                e.positive(marker["step"])
                observed.add((attempt["attempt"], marker["step"]))
    e.require(len(observed) <= 10000, "Observation budget exceeded")
    e.require(set(descriptors) <= observed, "Descriptor not observed")
    result = {"registered": [], "existing": [], "pending": [], "requests": []}
    for attempt, step in sorted(observed):
        candidates = descriptors.get((attempt, step), [])
        if not candidates:
            result["pending"].append({"attempt": attempt, "step": step})
            continue
        e.require(type(candidates) is list and 0 < len(candidates) <= 3, "Invalid descriptor batch")
        kinds = set()
        for candidate in candidates:
            record = dict(candidate, snapshot=snap_id)
            e.require(record["experiment"] == snapshot["experiment_id"] and
                      record["attempt"] == attempt and record["step"] == step, "Observation identity mismatch")
            e.from_snapshot(record, snapshot)
            e.require(record["kind"] not in kinds, "Duplicate descriptor kind")
            kinds.add(record["kind"])
            key = (record["experiment"], attempt, step, record["kind"])
            prior = known.get(key)
            if prior is not None:
                e.require(dict(record, snapshot=prior["snapshot"]) == prior, "Conflicting observed descriptor")
                ident = e.checkpoint(prior)
                result["existing"].append(ident)
            else:
                ident, created = registry.register(record, snapshot)
                known[key] = record
                result["registered" if created else "existing"].append(ident)
            if evaluation is not None:
                request_id, _ = registry.plan(ident, **evaluation)
                result["requests"].append(request_id)
    return result

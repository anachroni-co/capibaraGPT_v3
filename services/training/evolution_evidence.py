"""Strict runtime ranking: independent approval of a content-bound evidence bundle.

Legacy metadata selection remains available for research previews only.
"""
from services.training import evolution as e


def verify_bundle(node, spec, entry, trusted_bundles):
    e.fields(entry, "request report restore numeric")
    ident = e.checkpoint(node)
    job, report = entry["request"], entry["report"]
    restore, numeric = entry["restore"], entry["numeric"]
    e.require(e.digest(entry) in trusted_bundles, "Bundle not independently approved")
    e.fields(restore, "version artifact step byte_integrity_verified restore_verified finite_verified")
    e.fields(numeric, "version artifact schema elements profiles finite_verified")
    for receipt in (restore, numeric):
        e.require(type(receipt["version"]) is int and receipt["version"] == 1, "Invalid receipt version")
        e.require(receipt["artifact"] == node["artifact"], "Receipt artifact mismatch")
    e.require(node["kind"] == "full_state", "Full-state runtime evidence required")
    e.require(type(restore["step"]) is int and restore["step"] == node["step"], "Restore step mismatch")
    e.require(restore["byte_integrity_verified"] is True and restore["restore_verified"] is True
              and restore["finite_verified"] is False, "Restore evidence incomplete")
    e.require(numeric["schema"] == node["tensors"], "Tensor schema mismatch")
    e.positive(numeric["elements"])
    profiles = numeric["profiles"]
    e.require(type(profiles) is dict and bool(profiles), "Missing numeric profiles")
    total = 0
    finite = True
    for p in profiles.values():
        e.fields(p, "elements nan inf zeros min max")
        e.positive(p["elements"])
        for k in ("nan", "inf", "zeros"):
            e.require(type(p[k]) is int and p[k] >= 0, "Invalid numeric counts")
        e.require(p["nan"] + p["inf"] + p["zeros"] <= p["elements"], "Invalid numeric counts")
        total += p["elements"]
        finite = finite and p["nan"] == 0 and p["inf"] == 0
    e.require(total == numeric["elements"], "Numeric count mismatch")
    e.require(numeric["finite_verified"] is finite, "Numeric gate mismatch")
    e.require(report["integrity_ok"] is True and report["finite_ok"] is finite, "Report gate mismatch")
    e.evaluate(ident, node, spec, job, report, {e.digest(report)})
    return {"request": job, "report": report}


def runtime_selection(records, spec, bundles, trusted_bundles, snapshots):
    nodes, _ = e.lineage(records)
    evidence = {}
    for ident, bundle in bundles.items():
        e.require(ident in nodes, "Unknown evaluated checkpoint")
        evidence[ident] = verify_bundle(nodes[ident], spec, bundle, trusted_bundles)
    result = e.selection(records, spec, evidence,
                         {e.digest(v["report"]) for v in evidence.values()}, snapshots)
    result["approved_bundles"] = {ident: e.digest(bundle) for ident, bundle in bundles.items()}
    return result

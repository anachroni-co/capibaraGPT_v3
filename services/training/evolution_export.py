"""Sanitized content-addressed evolution export, with no network side effects."""
import json
import sqlite3
from contextlib import closing
from services.training import evolution as e
from services.training.evolution_evidence import verify_bundle


def export_evolution(path, experiment):
    e.hex_id(experiment,32)
    with closing(sqlite3.connect(str(path))) as db, db:
        db.execute("BEGIN")
        records = [json.loads(row[0]) for row in db.execute(
            "SELECT descriptor FROM evolution_checkpoints ORDER BY id")]
        nodes, _ = e.lineage(records)
        selected = {i:r for i,r in nodes.items() if r["experiment"] == experiment}
        e.require(bool(selected), "Unknown experiment")
        evaluations = []
        for ident, raw, request, protocol in db.execute("""SELECT b.id,b.payload,r.payload,r.protocol
            FROM evolution_bundles b JOIN evolution_requests r ON r.id=b.request_id
            ORDER BY b.id"""):
            job = json.loads(request)
            if job["checkpoint"] not in selected:
                continue
            bundle = json.loads(raw)
            e.require(e.digest(bundle) == ident and bundle["request"] == job, "Stored bundle mismatch")
            verify_bundle(selected[job["checkpoint"]], json.loads(protocol), bundle, {ident})
            decisions = [{"sequence":seq,"decision":decision} for seq,decision in db.execute(
                "SELECT sequence,decision FROM evolution_decisions WHERE bundle=? ORDER BY sequence",(ident,))]
            # Do not export arbitrary actor/reason strings, tensor names or scheduler job IDs.
            report = bundle["report"]
            evaluations.append({"bundle":ident,"checkpoint":job["checkpoint"],
                "request":e.digest(job),"protocol":job["protocol"],"target":job["target"],
                "scores":report["scores"],"integrity_ok":report["integrity_ok"],
                "finite_ok":report["finite_ok"],"regression_ok":report["regression_ok"],
                "decisions":decisions})
    payload = {"version":1,"experiment":experiment,"checkpoints":selected,"evaluations":evaluations}
    raw = json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
    e.require(len(raw)<=1024*1024,"Evolution export exceeds byte budget")
    return {"payload":payload,"sha256":e.digest(payload)}

"""Persist one immutable runtime observation per confirmed attempt."""
import json
import sqlite3
from contextlib import closing
from .runtime_schema import validate_runtime_record
from training.hpc.runtime_provenance import digest, canonical


def parse_provenance(text):
    found={}
    for line in text.splitlines():
        if len(line)>16384:
            continue
        try:
            obj=json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj,dict) or obj.get("kind")!="runtime_provenance":
            continue
        if set(obj)!={"kind","record","sha256"}:
            raise ValueError("Invalid provenance envelope")
        record=validate_runtime_record(obj["record"]).model_dump(mode="json",by_alias=True)
        if digest(record)!=obj["sha256"]:
            raise ValueError("Provenance digest mismatch")
        found[obj["sha256"]]=record
    if len(found)>1:
        raise ValueError("Conflicting runtime observations")
    return next(iter(found.items()),None)


class RuntimeEvidenceStore:
    def __init__(self,path):
        self.path=str(path)
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS runtime_evidence (
                experiment_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                job_id TEXT NOT NULL, sha256 TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(experiment_id,attempt))""")

    def ingest(self,ident,attempt,job_id,text):
        evidence=parse_provenance(text)
        if evidence is None:
            return None
        sha,record=evidence
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT job_id,specification FROM attempts WHERE experiment_id=? AND number=?",(ident,attempt)).fetchone()
            if row is None or row[0]!=job_id or not job_id:
                raise ValueError("Evidence does not match confirmed attempt")
            spec=json.loads(row[1])
            if record["schema_version"]=="1.1" and record["dataset_manifest_sha256"]!=spec["dataset_id"]:
                raise ValueError("Observed dataset manifest differs from requested identity")
            actual=record["specification"]
            if any(actual[k]!=spec[k] for k in ("preset","seq_len","batch_per_device","accumulation","max_steps","save_every","seed","learning_rate","precision")):
                raise ValueError("Observed specification differs")
            if actual["platform"]!="gpu" or actual["devices_per_node"]!=4 or record["runtime"]["process_count"]!=spec["nodes"]:
                raise ValueError("Observed allocation differs from MN5 request")
            previous=db.execute("SELECT job_id,sha256 FROM runtime_evidence WHERE experiment_id=? AND attempt=?",(ident,attempt)).fetchone()
            if previous is not None and previous!=(job_id,sha):
                raise ValueError("Immutable runtime observation conflict")
            db.execute("INSERT OR IGNORE INTO runtime_evidence VALUES (?,?,?,?,?)",(ident,attempt,job_id,sha,canonical(record).decode()))
        return {"sha256":sha,"record":record}

    def list(self,ident):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("SELECT attempt,job_id,sha256,payload FROM runtime_evidence WHERE experiment_id=? ORDER BY attempt",(ident,)).fetchall()
        return [{"attempt":n,"job_id":job,"sha256":sha,"record":json.loads(payload)} for n,job,sha,payload in rows]

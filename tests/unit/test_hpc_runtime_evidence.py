import json
import pytest
from services.training.local_database import open_local_database
from services.training.runtime_evidence import RuntimeEvidenceStore,parse_provenance
from services.training.schemas import ExperimentRequest
from training.hpc.runtime_provenance import digest


def sample(tmp_path):
    store,_,_,_=open_local_database(tmp_path/"db")
    spec=ExperimentRequest(dataset_id="corpus").model_dump()
    ident=store.create(spec)["id"]
    store.claim(ident)
    store.submitted(ident,"42")
    runtime={"python":"3.11.0","packages":dict.fromkeys(["jax","jaxlib","flax","optax","orbax-checkpoint","numpy"],"1.0"),"platform":"gpu","process_count":1,"local_devices":4,"global_devices":4,"device_kinds":["NVIDIA H100"]}
    record={"schema_version":"1.0","source":{"sha":"a"*40,"worktree_clean":True},"dataset_sha256":"b"*64,"dataset_digest_scope":"selected_token_shards_v1","tokenizer_sha256":None,"runtime":runtime,"runtime_sha256":digest(runtime),"specification":{k:v for k,v in spec.items() if k not in ("dataset_id","nodes","minutes")} | {"platform":"gpu","devices_per_node":4},"model_config_sha256":"c"*64,"provenance_status":"runtime_observed_not_attested"}
    return ident,RuntimeEvidenceStore(store.path),record


def line(record):
    return json.dumps({"kind":"runtime_provenance","record":record,"sha256":digest(record)})


def test_persistent_and_idempotent(tmp_path):
    ident,store,r=sample(tmp_path)
    assert store.ingest(ident,1,"42",line(r))==store.ingest(ident,1,"42",line(r))
    assert len(RuntimeEvidenceStore(store.path).list(ident))==1


def test_reject_wrong_job_and_conflict(tmp_path):
    ident,store,r=sample(tmp_path)
    with pytest.raises(ValueError):
        store.ingest(ident,1,"43",line(r))
    store.ingest(ident,1,"42",line(r))
    r["dataset_sha256"]="d"*64
    with pytest.raises(ValueError):
        store.ingest(ident,1,"42",line(r))


def test_reject_tampering_and_extra_fields(tmp_path):
    ident,store,r=sample(tmp_path)
    obj=json.loads(line(r))
    obj["record"]["dataset_sha256"]="d"*64
    with pytest.raises(ValueError):
        parse_provenance(json.dumps(obj))
    r["private_path"]="/secret"
    with pytest.raises(ValueError):
        parse_provenance(line(r))


def test_reject_wrong_effective_spec(tmp_path):
    ident,store,r=sample(tmp_path)
    r["specification"]["seed"]=43
    with pytest.raises(ValueError):
        store.ingest(ident,1,"42",line(r))


def test_absent_evidence_not_fabricated(tmp_path):
    ident,store,r=sample(tmp_path)
    assert store.ingest(ident,1,"42","ordinary logs")==None
    assert store.list(ident)==[]


def test_managed_manifest_binding(tmp_path):
    import sqlite3
    ident,store,r=sample(tmp_path)
    with sqlite3.connect(store.path) as db:
        spec=json.loads(db.execute("SELECT specification FROM attempts WHERE experiment_id=?",(ident,)).fetchone()[0])
        spec["dataset_id"]="d"*64
        db.execute("UPDATE attempts SET specification=? WHERE experiment_id=?",(json.dumps(spec),ident))
    r.update(schema_version="1.1",dataset_manifest_sha256="e"*64,tokenizer_sha256="f"*64)
    with pytest.raises(ValueError,match="manifest differs"):
        store.ingest(ident,1,"42",line(r))
    r["dataset_manifest_sha256"]="d"*64
    assert store.ingest(ident,1,"42",line(r))["record"]==r

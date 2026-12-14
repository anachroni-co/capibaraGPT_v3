import hashlib
import pytest
from services.training.registry_export import canonical_bytes, export_manifest
from services.training.schemas import ExperimentRequest
from services.training.experiment_service import ExperimentStore


def sample(tmp_path):
    store = ExperimentStore(tmp_path/"db")
    exp = store.create(ExperimentRequest(dataset_id="corpus").model_dump())
    ident = exp["id"]
    store.claim(ident)
    store.submitted(ident,"42")
    store.observe(ident,"42","TIMEOUT")
    store.claim_recovery(ident,20)
    store.recovery_submitted(ident,"43")
    return store.get(ident),store.attempts(ident)


def test_deterministic_lineage(tmp_path):
    exp, rows = sample(tmp_path)
    a = export_manifest(exp,rows,"marenostrum5")
    assert a == export_manifest(exp,rows,"marenostrum5")
    assert a["sha256"] == hashlib.sha256(canonical_bytes(a["manifest"])).hexdigest()
    assert a["manifest"]["attempts"][1]["parent_number"] == 1
    assert a["manifest"]["source"] is None
    assert a["manifest"]["provenance_status"] == "unverified"


def test_internal_fields_not_exported(tmp_path):
    exp,rows = sample(tmp_path)
    exp["secret"] = "never-export"
    rows[0]["private_path"] = "/private/ssh"
    data = canonical_bytes(export_manifest(exp,rows,"marenostrum5"))
    assert b"never-export" not in data and b"/private/ssh" not in data


def test_reject_invalid_lineage(tmp_path):
    exp,rows = sample(tmp_path)
    rows[1]["parent_number"] = 2
    with pytest.raises(ValueError):
        export_manifest(exp,rows,"marenostrum5")


def test_reject_unknown_specification(tmp_path):
    exp,rows = sample(tmp_path)
    exp["specification"]["token"] = "secret"
    with pytest.raises(ValueError):
        export_manifest(exp,rows,"marenostrum5")


def test_provenance_never_claimed_verified(tmp_path):
    exp,rows = sample(tmp_path)
    result = export_manifest(exp,rows,"marenostrum5",
        {"source_sha":"a"*40,"dataset_sha256":"b"*64})
    assert result["manifest"]["provenance_status"] == "unverified"
    with pytest.raises(ValueError):
        export_manifest(exp,rows,"marenostrum5",
            {"source_sha":"a"*40,"dataset_sha256":"b"*64,"token":"secret"})

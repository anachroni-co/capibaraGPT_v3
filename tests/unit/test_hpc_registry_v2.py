from unittest.mock import Mock
import hashlib
import pytest
from services.training.registry_export import export_manifest,canonical_bytes
from services.training.registry_export_v2 import export_v2,collect_attempt
from services.training.registry_versions import validate_manifest,manifest_data
from services.training.sync_outbox import SyncOutbox
from services.training.schemas import ExperimentRequest
from training.hpc.compute_provider import JobRef


def sample():
    spec=ExperimentRequest(dataset_id="corpus").model_dump()
    exp={"id":"a"*32,"specification":spec}
    attempts=[{"experiment_id":exp["id"],"specification":spec,"number":1,"state":"COMPLETED","job_id":"42","parent_number":None,"checkpoint_step":None}]
    return exp,attempts


def observation():
    p=Mock()
    p.logs.return_value='{"step":1,"loss":2.0,"tokens":128,"tokens_per_second":64.0}'
    p.checkpoints.return_value=[{"step":20,"metadata_present":True,"name":"private-path"}]
    p.accounting.return_value={"elapsed_seconds":3600,"allocated_gpus":4,"allocated_gpu_hours":4.0}
    return collect_attempt(p,JobRef("marenostrum5","42"),1,4)


def test_v1_canonical_bytes_unchanged():
    exp,a=sample()
    v1=export_manifest(exp,a,"marenostrum5")
    assert hashlib.sha256(canonical_bytes(manifest_data(validate_manifest(v1["manifest"])))).hexdigest()==v1["sha256"]


def test_v2_queue_preserves_snapshot(tmp_path):
    exp,a=sample()
    v2=export_v2(exp,a,"marenostrum5",[observation()])
    q=SyncOutbox(tmp_path/"db")
    assert q.enqueue(v2)==q.enqueue(v2)
    assert q.claim_next()["manifest"]==v2["manifest"]
    assert q.claim_next() is None
    assert "private-path" not in str(v2)


def test_wrong_job_rejected():
    exp,a=sample()
    o=observation()
    o["job_id"]="43"
    with pytest.raises(ValueError):
        export_v2(exp,a,"marenostrum5",[o])


def test_missing_remote_values_are_null():
    p=Mock()
    p.logs.side_effect=TimeoutError()
    p.checkpoints.side_effect=TimeoutError()
    p.accounting.side_effect=TimeoutError()
    o=collect_attempt(p,JobRef("marenostrum5","42"),1,4)
    assert o["metrics"] is None and o["checkpoints"] is None and o["accounting"] is None


def test_false_checkpoint_verification_rejected():
    exp,a=sample()
    o=observation()
    o["checkpoints"][0]["restore_verified"]=True
    with pytest.raises(ValueError):
        export_v2(exp,a,"marenostrum5",[o])

import base64
import httpx
import pytest
from services.training.github_registry import GitHubRegistry,publish_next,reconcile
from services.training.registry_export import export_manifest,canonical_bytes
from services.training.schemas import ExperimentRequest
from services.training.sync_outbox import SyncOutbox


def setup(tmp_path,private=True,fail=False):
    envelope=export_manifest({"id":"a"*32,"specification":ExperimentRequest(dataset_id="corpus").model_dump()},[],"marenostrum5")
    queue=SyncOutbox(tmp_path/"db")
    digest=queue.enqueue(envelope)
    state={"raw":None,"writes":0}
    def handler(req):
        if req.url.path.endswith("capibara-training-registry"):
            return httpx.Response(200,json={"private":private,"full_name":"anachroni-co/capibara-training-registry"})
        if "/git/ref/" in req.url.path:
            return httpx.Response(200,json={"object":{"sha":"b"*40}})
        if req.method=="PUT":
            import json
            state["writes"]+=1
            state["raw"]=base64.b64decode(json.loads(req.content)["content"])
            if fail:
                raise httpx.ReadTimeout("lost response")
            return httpx.Response(201)
        if state["raw"] is None:
            return httpx.Response(404)
        return httpx.Response(200,json={"type":"file","encoding":"base64","content":base64.b64encode(state["raw"]).decode()})
    registry=GitHubRegistry("test-token",client=httpx.Client(transport=httpx.MockTransport(handler)))
    return queue,registry,digest,state,envelope


def test_publish_and_release_payload(tmp_path):
    q,r,d,s,e=setup(tmp_path)
    assert publish_next(q,r)=="b"*40
    assert s["raw"]==canonical_bytes(e["manifest"])
    assert q.status(d)["state"]=="PUBLISHED"
    assert q.discard_published_payload(d)
    assert q.enqueue(e)==d
    assert publish_next(q,r) is None
    assert s["writes"]==1


def test_public_repository_rejected(tmp_path):
    q,r,d,s,e=setup(tmp_path,private=False)
    with pytest.raises(ValueError):
        publish_next(q,r)
    assert q.status(d)["state"]=="PENDING"
    assert s["writes"]==0


def test_lost_response_reconciles_without_second_write(tmp_path):
    q,r,d,s,e=setup(tmp_path,fail=True)
    with pytest.raises(httpx.ReadTimeout):
        publish_next(q,r)
    assert q.status(d)["state"]=="PUBLISHING"
    assert reconcile(q,r,d)=="b"*40
    assert s["writes"]==1


def test_conflicting_remote_never_overwritten(tmp_path):
    q,r,d,s,e=setup(tmp_path)
    s["raw"]=b"wrong"
    with pytest.raises(ValueError):
        publish_next(q,r)
    assert s["writes"]==0

from unittest.mock import patch
import pytest
from services.training.cpu_queue import CPUQueue
from services.training.local_database import open_local_database


def setup(tmp_path):
    p=tmp_path/"doc.txt"
    p.write_text("hello")
    m=tmp_path/"model.model"
    m.write_bytes(b"model")
    _,_,l,c=open_local_database(tmp_path/"db")
    return CPUQueue(l,c,{"doc":str(p)},{"model":str(m)},tmp_path/"corpus",tmp_path/"shards","a"*40)


def test_approved_ids_and_dedup(tmp_path):
    q=setup(tmp_path)
    with pytest.raises(ValueError):
        q.enqueue(["/etc/passwd"],"model",100)
    first=q.enqueue(["doc"],"model",100)
    assert q.enqueue(["doc"],"model",100)["id"]==first["id"]
    assert q.list()[0]["state"]=="QUEUED"


def test_worker_pipeline(tmp_path):
    q=setup(tmp_path)
    first=q.enqueue(["doc"],"model",100)
    with patch("services.training.cpu_queue.prepare_text",return_value={"sha256":"b"*64}) as text,patch("services.training.cpu_queue.prepare_shards",return_value={"sha256":"c"*64}) as shards:
        assert q.run_one()==first["id"]
        text.assert_called_once()
        shards.assert_called_once()
    assert q.list()[0]["dataset_sha256"]=="c"*64
    assert q.run_one() is None


def test_failure_blocks_reexecution(tmp_path):
    q=setup(tmp_path)
    q.enqueue(["doc"],"model",100)
    with patch("services.training.cpu_queue.prepare_text",side_effect=RuntimeError("failure")):
        with pytest.raises(RuntimeError):
            q.run_one()
    assert q.list()[0]["state"]=="UNCERTAIN"
    with pytest.raises(ValueError):
        q.run_one()

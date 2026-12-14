"""Real local pipeline through the production API factory and dispatcher.

No scheduler, SSH, GitHub or GUI calls. Temporary synthetic data only.
"""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import sentencepiece as spm
from fastapi.testclient import TestClient
from services.training.app import app_factory
from services.training.native_inputs import NativeInputs
from services.training.cpu_shards import SPECIAL,verify_dataset
from services.training.artifact_catalog import ArtifactCatalog


def test_local_controller_restart_and_receipt_recovery(tmp_path,monkeypatch):
    doc=tmp_path/"doc.txt"
    doc.write_text("hello world hello world "*30)
    prefix=tmp_path/"model"
    spm.SentencePieceTrainer.train(input=str(doc),model_prefix=str(prefix),model_type="bpe",
        vocab_size=32,hard_vocab_limit=False,pad_id=0,unk_id=1,bos_id=2,eos_id=3,
        pad_piece="<pad>",unk_piece="<unk>",bos_piece="<bos>",eos_piece="<eos>",
        user_defined_symbols=list(SPECIAL[4:]),num_threads=1)
    db=tmp_path/"studio.db"
    profile=tmp_path/"profile.json"
    profile.write_text(json.dumps({"studio_db":str(db),"ssh_alias":"ci-never-connect",
        "cluster":{"account":"ci","partition":"ci","qos":"ci","repository":"/repo",
        "python":"/venv/python","experiment_root":"/runs","max_nodes":1,"max_minutes":5,
        "cpus_per_node":4,"memory_gb":16,"total_gpu_minutes":20},
        "local_shard_root":str(tmp_path/"shards"),
        "cpu_preparation":{"documents":{},"models":{},"corpus_root":str(tmp_path/"corpus"),"implementation_sha":"a"*40}}))
    monkeypatch.setenv("CAPIBARA_TRAINING_PROFILE",str(profile))
    monkeypatch.setenv("CAPIBARA_TRAINING_TOKEN","x"*40)
    monkeypatch.delenv("CAPIBARA_CODESPACES_CLIENT",raising=False)
    monkeypatch.delenv("CODESPACES",raising=False)
    headers={"Authorization":"Bearer "+"x"*40}
    with TestClient(app_factory(),headers=headers) as client:
        assert client.get("/connectivity").json()["remote_enabled"] is False
        assert client.post("/experiments/unknown/submit").status_code==409
        n=NativeInputs(db)
        doc_id=n.register("document",[str(doc)])[0]
        model_id=n.register("model",[str(prefix.with_suffix(".model"))])[0]
        assert doc_id in client.get("/cpu/options").json()["documents"]
        request={"documents":[doc_id],"model":model_id,"shard_tokens":16}
        result=client.post("/cpu/tasks",json=request)
        assert result.status_code==202
        ident=result.json()["id"]
    # Real separate worker process with same persistent profile.
    result=subprocess.run([sys.executable,"-m","services.training.local_dispatcher"],
        capture_output=True,text=True,timeout=60,check=True)
    assert json.loads(result.stdout)["task_id"]==ident
    with TestClient(app_factory(),headers=headers) as client:
        row=client.get("/cpu/tasks").json()["tasks"][0]
        assert row["state"]=="COMPLETED"
        digest=row["dataset_sha256"]
        path=ArtifactCatalog(db).lookup(digest)["locator"]
        assert verify_dataset(path)["total_tokens"]>16
        assert client.post("/cpu/tasks",json=request).json()["id"]==ident
        assert client.get("/workers/status").json()["dispatch_blocked"] is False
        # Simulate lost final queue acknowledgement; preserve real ledger receipts.
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE cpu_tasks SET state='UNCERTAIN',dataset_sha256=NULL WHERE id=?",(ident,))
        with patch("services.training.cpu_queue.prepare_text",side_effect=AssertionError("reprocessing")),patch("services.training.cpu_queue.prepare_shards",side_effect=AssertionError("reprocessing")):
            recovered=client.post(f"/workers/cpu/{ident}/reconcile",json={"confirmed":True})
        assert recovered.status_code==200
        assert client.get("/cpu/tasks").json()["tasks"][0]["dataset_sha256"]==digest
        assert client.get("/workers/status").json()["dispatch_blocked"] is False
        assert client.get("/connectivity").json()["remote_enabled"] is False

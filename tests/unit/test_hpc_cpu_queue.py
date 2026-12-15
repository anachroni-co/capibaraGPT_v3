from unittest.mock import patch
import pytest
from services.training.cpu_queue import CPUQueue, MODEL_VOCAB_SIZE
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
    # A different valid queued task must also remain blocked. Assert that
    # the guard, not a later processing error, is responsible.
    second=q.enqueue(["doc"],"model",101)["id"]
    with patch("services.training.cpu_queue.prepare_text",return_value={"sha256":"b"*64}) as normal,patch("services.training.cpu_queue.prepare_shards",return_value={"sha256":"c"*64}) as encode:
        with pytest.raises(ValueError,match="CPU operation requires reconciliation"):
            q.run_one()
        normal.assert_not_called()
        encode.assert_not_called()
    states={row["id"]:row["state"] for row in q.list()}
    assert states[second]=="QUEUED"
    assert set(states.values())=={"QUEUED","UNCERTAIN"}


def test_changed_input_creates_distinct_request(tmp_path):
    q=setup(tmp_path)
    a=q.enqueue(["doc"],"model",100)
    q.documents["doc"] = str(tmp_path/"doc.txt")
    (tmp_path/"doc.txt").write_text("different")
    b=q.enqueue(["doc"],"model",100)
    assert a["id"]!=b["id"]


def test_reconcile_requires_completed_receipts(tmp_path):
    import sqlite3
    q=setup(tmp_path)
    ident=q.enqueue(["doc"],"model",100)["id"]
    with sqlite3.connect(q.path) as db:
        db.execute("UPDATE cpu_tasks SET state='UNCERTAIN' WHERE id=?",(ident,))
    with pytest.raises(ValueError,match="completed processing receipt"):
        q.reconcile_committed(ident)
    assert q.list()[0]["state"]=="UNCERTAIN"


def test_reconcile_verified_results_without_reprocessing(tmp_path):
    import sqlite3,json,hashlib
    import numpy as np
    import sentencepiece as spm
    from services.training.processing_ledger import operation_key
    from services.training.cpu_shards import file_digest
    q=setup(tmp_path)
    ident=q.enqueue(["doc"],"model",100)["id"]
    request=q.list()[0]["request"]
    corpus=tmp_path/"corpus.jsonl"
    corpus.write_text('{"text":"hello"}\n')
    sha=file_digest(corpus)
    q.catalog.register(sha,corpus.stat().st_size,"local",str(corpus))
    identity=hashlib.sha256(json.dumps(sorted(set(request["input_digests"]))).encode()).hexdigest()
    k=operation_key(input_sha256=identity,operation="normalize_exact_dedup",implementation_sha=q.revision,parameters={"format":"jsonl-v1","normalization":"NFC-LF-strip"})
    q.ledger.claim(k,"local_cpu")
    q.ledger.complete(k,"local_cpu",sha)
    bundle=tmp_path/"bundle"
    bundle.mkdir()
    shard=bundle/"shard_00000.npy"
    np.save(shard,np.array([2,4,3],dtype=np.int32))
    manifest=bundle/"dataset-manifest.json"
    manifest.write_text(json.dumps({"schema_version":"1.0","corpus_sha256":sha,"tokenizer_sha256":request["model_sha256"],"implementation_sha":q.revision,"sentencepiece_version":spm.__version__,"shard_tokens":100,"model_vocab_size":MODEL_VOCAB_SIZE,"vocab_size":32,"total_tokens":3,"shards":[{"name":shard.name,"sha256":file_digest(shard),"size_bytes":shard.stat().st_size,"tokens":3}]}))
    d=file_digest(manifest)
    q.catalog.register(d,manifest.stat().st_size,"local",str(manifest))
    k=operation_key(input_sha256=sha,operation="sentencepiece_shards",implementation_sha=q.revision,parameters={"model_sha256":request["model_sha256"],"sentencepiece":spm.__version__,"shard_tokens":100,"model_vocab_size":MODEL_VOCAB_SIZE,"format":"npy-int32-v1"})
    q.ledger.claim(k,"local_cpu")
    q.ledger.complete(k,"local_cpu",d)
    with sqlite3.connect(q.path) as db:
        db.execute("UPDATE cpu_tasks SET state='UNCERTAIN' WHERE id=?",(ident,))
    with patch("services.training.cpu_queue.prepare_text") as normal,patch("services.training.cpu_queue.prepare_shards") as encode:
        assert q.reconcile_committed(ident)==ident
        normal.assert_not_called()
        encode.assert_not_called()
    assert q.list()[0]["dataset_sha256"]==d


def test_prepared_vocab_matches_native_presets():
    # train_jax_hpc.py hands get_preset_config(preset).vocab_size to
    # DistributedTokenDataset, which requires an exact manifest match.
    from config.model_config import get_preset_config
    from training.hpc.experiment_config import ExperimentConfig
    import dataclasses
    presets={"small","medium","large"}
    assert {f.default for f in dataclasses.fields(ExperimentConfig) if f.name=="preset"}<=presets
    assert {get_preset_config(p).vocab_size for p in presets}=={MODEL_VOCAB_SIZE}

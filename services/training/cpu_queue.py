"""Persistent local CPU preparation queue over approved immutable input IDs."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from .cpu_pipeline import inspect_inputs,prepare_text
from .cpu_shards import prepare_shards, file_digest, verify_dataset
from .processing_ledger import operation_key
from .worker_lock import worker_lock
from .native_inputs import NativeInputs

# Vocabulary size of the native model presets (config/model_config.py: small,
# medium, large). train_jax_hpc.py requires the dataset manifest to match it
# exactly. Kept as a constant because the desktop package ships services/training
# without config/; tests/unit/test_hpc_cpu_queue.py guards against drift.
MODEL_VOCAB_SIZE=50257


class CPUQueue:
    def __init__(self,ledger,catalog,documents,models,corpus_root,shard_root,revision):
        if Path(ledger.path).resolve()!=Path(catalog.path).resolve():
            raise ValueError("Shared local database required")
        if not re.fullmatch(r"[a-f0-9]{40}",revision):
            raise ValueError("Pinned implementation revision required")
        self.ledger,self.catalog=ledger,catalog
        self.path=catalog.path
        self.documents=dict(documents)
        self.models=dict(models)
        self.corpus_root=Path(corpus_root).resolve()
        self.shard_root=Path(shard_root).resolve()
        self.revision=revision
        self.native=NativeInputs(self.path)
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS cpu_tasks (
                id INTEGER PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
                request TEXT NOT NULL,state TEXT NOT NULL,
                corpus_sha256 TEXT,dataset_sha256 TEXT)""")

    def options(self):
        return {"documents":sorted(set(self.documents)|set(self.native.ids("document"))),"models":sorted(set(self.models)|set(self.native.ids("model"))),
                "normalization":"NFC-LF-strip","deduplication":"exact","max_documents":256}

    def _file(self,mapping,ident):
        if ident.startswith("native-"):
            return self.native.resolve("document" if mapping is self.documents else "model",ident)
        if ident not in mapping:
            raise ValueError("Unknown approved input")
        p=Path(mapping[ident])
        if not p.is_absolute() or p.is_symlink() or not p.is_file():
            raise ValueError("Approved input unavailable")
        return p

    def enqueue(self,documents,model,shard_tokens):
        if not isinstance(documents,list) or not 1<=len(documents)<=256 or any(not isinstance(d,str) for d in documents) or len(set(documents))!=len(documents):
            raise ValueError("Invalid document selection")
        if not isinstance(model,str) or type(shard_tokens) is not int or not 2<=shard_tokens<=10_000_000:
            raise ValueError("Invalid model or shard size")
        docs=sorted(documents)
        for d in docs:
            self._file(self.documents,d)
        self._file(self.models,model)
        inputs=inspect_inputs([self._file(self.documents,d) for d in docs])
        encoding=inspect_inputs([self._file(self.models,model)])[0]
        request={"documents":docs,"model":model,"shard_tokens":shard_tokens,"revision":self.revision,
                 "input_digests":[x['sha256'] for x in inputs],"model_sha256":encoding['sha256']}
        payload=json.dumps(request,sort_keys=True,separators=(",",":"))
        key=hashlib.sha256(payload.encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT id,state FROM cpu_tasks WHERE request_key=?",(key,)).fetchone()
            if row:
                return {"id":row[0],"state":row[1],"reused_request":True}
            ident=db.execute("INSERT INTO cpu_tasks(request_key,request,state) VALUES (?,?,'QUEUED')",(key,payload)).lastrowid
        return {"id":ident,"state":"QUEUED","reused_request":False}

    def list(self,limit=50,offset=0):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("SELECT id,request,state,corpus_sha256,dataset_sha256 FROM cpu_tasks ORDER BY id DESC LIMIT ? OFFSET ?",(limit,offset)).fetchall()
        return [{"id":r[0],"request":json.loads(r[1]),"state":r[2],"corpus_sha256":r[3],"dataset_sha256":r[4]} for r in rows]

    def run_one(self):
        with worker_lock(self.path):
            with closing(sqlite3.connect(self.path)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM cpu_tasks WHERE state IN ('RUNNING','UNCERTAIN')").fetchone():
                    raise ValueError("CPU operation requires reconciliation")
                row=db.execute("SELECT id,request FROM cpu_tasks WHERE state='QUEUED' ORDER BY id LIMIT 1").fetchone()
                if not row:
                    return None
                ident,raw=row
                request=json.loads(raw)
                if request["revision"]!=self.revision:
                    raise ValueError("Queued implementation revision changed")
                db.execute("UPDATE cpu_tasks SET state='RUNNING' WHERE id=?",(ident,))
            try:
                paths=[self._file(self.documents,d) for d in request["documents"]]
                model=self._file(self.models,request["model"])
                inputs=inspect_inputs(paths)
                if 'input_digests' in request and ([x['sha256'] for x in inputs]!=request['input_digests'] or file_digest(model)!=request['model_sha256']):
                    raise ValueError('Queued input content changed')
                corpus=prepare_text(inputs,self.corpus_root,self.ledger,self.catalog,self.revision)
                with closing(sqlite3.connect(self.path)) as db,db:
                    db.execute("UPDATE cpu_tasks SET corpus_sha256=? WHERE id=?",(corpus["sha256"],ident))
                dataset=prepare_shards(corpus["sha256"],model,self.shard_root,self.ledger,self.catalog,self.revision,shard_tokens=request["shard_tokens"],model_vocab_size=MODEL_VOCAB_SIZE)
                with closing(sqlite3.connect(self.path)) as db,db:
                    db.execute("UPDATE cpu_tasks SET state='COMPLETED',dataset_sha256=? WHERE id=? AND state='RUNNING'",(dataset["sha256"],ident))
            except Exception:
                with closing(sqlite3.connect(self.path)) as db,db:
                    db.execute("UPDATE cpu_tasks SET state='UNCERTAIN' WHERE id=? AND state='RUNNING'",(ident,))
                raise
            return ident

    def _verified_receipt(self,key):
        row=self.ledger.lookup(key)
        if not row or row["target"]!="local_cpu" or row["state"]!="COMPLETED":
            raise ValueError("No completed processing receipt")
        artifact=self.catalog.lookup(row["output_sha256"])
        if not artifact or artifact["owner"]!="local":
            raise ValueError("Local canonical artifact required")
        p=Path(artifact["locator"])
        if p.is_symlink() or not p.is_file() or file_digest(p)!=row["output_sha256"]:
            raise ValueError("Canonical artifact integrity mismatch")
        return artifact

    def reconcile_committed(self,ident):
        """Recover only completed, content-bound ledger results; no processing."""
        import sentencepiece as spm
        with worker_lock(self.path):
            with closing(sqlite3.connect(self.path)) as db:
                row=db.execute("SELECT request,state,corpus_sha256 FROM cpu_tasks WHERE id=?",(ident,)).fetchone()
            if not row or row[1] not in ("RUNNING","UNCERTAIN"):
                raise ValueError("Unresolved CPU task required")
            request=json.loads(row[0])
            if request["revision"]!=self.revision or not request.get("input_digests") or not request.get("model_sha256"):
                raise ValueError("Task lacks pinned input identity")
            identity=hashlib.sha256(json.dumps(sorted(set(request["input_digests"]))).encode()).hexdigest()
            corpus_key=operation_key(input_sha256=identity,operation="normalize_exact_dedup",
                implementation_sha=self.revision,parameters={"format":"jsonl-v1","normalization":"NFC-LF-strip"})
            corpus=self._verified_receipt(corpus_key)
            if row[2] is not None and row[2]!=corpus["sha256"]:
                raise ValueError("Corpus receipt mismatch")
            dataset_key=operation_key(input_sha256=corpus["sha256"],operation="sentencepiece_shards",
                implementation_sha=self.revision,parameters={"model_sha256":request["model_sha256"],
                    "sentencepiece":spm.__version__,"shard_tokens":request["shard_tokens"],
                    "model_vocab_size":MODEL_VOCAB_SIZE,"format":"npy-int32-v1"})
            dataset=self._verified_receipt(dataset_key)
            manifest=verify_dataset(dataset["locator"])
            if (manifest["corpus_sha256"],manifest["tokenizer_sha256"],manifest["implementation_sha"],
                manifest["shard_tokens"],manifest["model_vocab_size"],manifest["sentencepiece_version"])!=(
                corpus["sha256"],request["model_sha256"],self.revision,request["shard_tokens"],MODEL_VOCAB_SIZE,spm.__version__):
                raise ValueError("Dataset receipt mismatch")
            with closing(sqlite3.connect(self.path)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("""UPDATE cpu_tasks SET state='COMPLETED',corpus_sha256=?,dataset_sha256=?
                    WHERE id=? AND state IN ('RUNNING','UNCERTAIN')""",(corpus["sha256"],dataset["sha256"],ident)).rowcount!=1:
                    raise ValueError("Task state changed")
            return ident


def configured_cpu_queue(cfg,ledger,catalog):
    options=cfg.get("cpu_preparation")
    if not options:
        return None
    return CPUQueue(ledger,catalog,options["documents"],options["models"],
                    options["corpus_root"],cfg["local_shard_root"],options["implementation_sha"])

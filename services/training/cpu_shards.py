"""CPU-only SentencePiece encoding into immutable NumPy shards."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .processing_ledger import operation_key

SPECIAL=("<pad>","<unk>","<bos>","<eos>","<tool>","</tool>","<result>","</result>","<think>","</think>","<sep>")


def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()


def verify_dataset(manifest_path):
    path=Path(manifest_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing canonical manifest")
    manifest=json.loads(path.read_bytes())
    if manifest["schema_version"]!="1.0":
        raise ValueError("Unsupported dataset manifest")
    expected=set()
    total=0
    for i,entry in enumerate(manifest["shards"]):
        name=f"shard_{i:05d}.npy"
        if entry["name"]!=name:
            raise ValueError("Invalid shard identity")
        p=path.parent/name
        expected.add(name)
        if p.is_symlink() or not p.is_file() or p.stat().st_size!=entry["size_bytes"] or file_digest(p)!=entry["sha256"]:
            raise ValueError("Shard integrity mismatch")
        a=np.load(p,mmap_mode="r",allow_pickle=False)
        if a.dtype!=np.dtype("int32") or a.ndim!=1 or len(a)!=entry["tokens"] or not len(a):
            raise ValueError("Invalid shard geometry")
        for start in range(0,len(a),65536):
            chunk=a[start:start+65536]
            if chunk.min()<0 or chunk.max()>=manifest["vocab_size"]:
                raise ValueError("Token outside vocabulary")
        total+=len(a)
    if {p.name for p in path.parent.glob("*.npy")}!=expected or not total or total!=manifest["total_tokens"]:
        raise ValueError("Dataset inventory mismatch")
    return manifest


def prepare_shards(corpus_sha,model_path,output_root,ledger,catalog,implementation_sha,
                   *,shard_tokens=1_000_000,model_vocab_size=32000,max_record_bytes=128*1024*1024):
    import sentencepiece as spm
    if type(shard_tokens) is not int or not 2<=shard_tokens<=10_000_000:
        raise ValueError("Invalid shard size")
    if type(model_vocab_size) is not int or not 11<=model_vocab_size<=2**31-1:
        raise ValueError("Invalid model vocabulary")
    corpus=catalog.lookup(corpus_sha)
    if not corpus or corpus["owner"]!="local":
        raise ValueError("Local canonical corpus required")
    source=Path(corpus["locator"])
    model=Path(model_path)
    if any(p.is_symlink() or not p.is_file() for p in (source,model)):
        raise ValueError("Regular corpus and tokenizer files required")
    with model.open("rb") as f:
        model_bytes=f.read(64*1024*1024+1)
    if len(model_bytes)>64*1024*1024:
        raise ValueError("Tokenizer model too large")
    model_sha=hashlib.sha256(model_bytes).hexdigest()
    sp=spm.SentencePieceProcessor(model_proto=model_bytes)
    vocab=sp.get_piece_size()
    if vocab>model_vocab_size or vocab<len(SPECIAL) or (sp.pad_id(),sp.unk_id(),sp.bos_id(),sp.eos_id())!=(0,1,2,3) or any(sp.id_to_piece(i)!=piece for i,piece in enumerate(SPECIAL[4:],4)):
        raise ValueError("Incompatible tokenizer vocabulary or special IDs")
    key=operation_key(input_sha256=corpus_sha,operation="sentencepiece_shards",
                      implementation_sha=implementation_sha,
                      parameters={"model_sha256":model_sha,"sentencepiece":spm.__version__,
                                  "shard_tokens":shard_tokens,"model_vocab_size":model_vocab_size,"format":"npy-int32-v1"})
    prior=ledger.lookup(key)
    if prior:
        if prior["state"]!="COMPLETED":
            raise ValueError("Existing claim requires reconciliation")
        artifact=catalog.lookup(prior["output_sha256"])
        if not artifact or artifact["owner"]!="local" or file_digest(artifact["locator"])!=prior["output_sha256"]:
            raise ValueError("Canonical manifest unavailable")
        verify_dataset(artifact["locator"])
        return artifact
    if not ledger.claim(key,"local_cpu"):
        raise ValueError("Operation already claimed")
    root=Path(output_root).resolve()/key
    root.mkdir(parents=True,exist_ok=False)
    buffer=np.empty(shard_tokens,dtype=np.int32)
    used=0
    entries=[]
    total=0
    def flush():
        nonlocal used,total
        if not used:
            return
        path=root/f"shard_{len(entries):05d}.npy"
        with path.open("xb") as f:
            np.save(f,buffer[:used],allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        entries.append({"name":path.name,"sha256":file_digest(path),"size_bytes":path.stat().st_size,"tokens":used})
        total+=used
        used=0
    digest=hashlib.sha256()
    with source.open("rb") as f:
        while True:
            line=f.readline(max_record_bytes+1)
            if not line:
                break
            if len(line)>max_record_bytes:
                raise ValueError("Corpus record too large")
            digest.update(line)
            obj=json.loads(line)
            if not isinstance(obj,dict) or not isinstance(obj.get("text"),str) or not obj["text"]:
                raise ValueError("Invalid normalized corpus record")
            ids=sp.encode(obj["text"],out_type=int,add_bos=True,add_eos=True)
            if any(type(i) is not int or not 0<=i<vocab for i in ids):
                raise ValueError("Token outside vocabulary")
            offset=0
            while offset<len(ids):
                n=min(shard_tokens-used,len(ids)-offset)
                buffer[used:used+n]=ids[offset:offset+n]
                used+=n
                offset+=n
                if used==shard_tokens:
                    flush()
    if digest.hexdigest()!=corpus_sha:
        raise ValueError("Corpus changed or digest mismatch")
    flush()
    if not total:
        raise ValueError("Empty token dataset")
    manifest={"schema_version":"1.0","corpus_sha256":corpus_sha,"tokenizer_sha256":model_sha,
              "vocab_size":vocab,"model_vocab_size":model_vocab_size,"total_tokens":total,
              "shard_tokens":shard_tokens,"shards":entries,"implementation_sha":implementation_sha,
              "sentencepiece_version":spm.__version__}
    path=root/"dataset-manifest.json"
    payload=canonical(manifest)
    with path.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    sha=hashlib.sha256(payload).hexdigest()
    verify_dataset(path)
    catalog.register(sha,len(payload),"local",str(path))
    ledger.complete(key,"local_cpu",sha)
    return catalog.lookup(sha)

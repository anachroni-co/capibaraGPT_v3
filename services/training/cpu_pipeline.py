"""Bounded local CPU ingestion of explicit UTF-8 text files."""
import hashlib
from pathlib import Path
import unicodedata
import json
from .processing_ledger import operation_key


def inspect_inputs(paths, *, max_bytes=64*1024*1024):
    """Fingerprint explicit files without copying or following symlinks."""
    rows=[]
    for raw in paths:
        p=Path(raw)
        if p.is_symlink() or not p.is_file():
            raise ValueError("Expected regular non-symlink input")
        if p.stat().st_size>max_bytes:
            raise ValueError("Input exceeds per-document limit")
        with p.open("rb") as f:
            data=f.read(max_bytes+1)
        if len(data)>max_bytes:
            raise ValueError("Input exceeds per-document limit")
        rows.append({"path":str(p.resolve()),"sha256":hashlib.sha256(data).hexdigest(),"size":len(data)})
    if not rows:
        raise ValueError("No inputs")
    return rows


def prepare_text(rows, output_root, ledger, catalog, implementation_sha, *, max_bytes=64*1024*1024):
    """Normalize/dedup once, write a canonical JSONL artifact. Fail closed on interruption."""
    identity=hashlib.sha256(json.dumps(sorted({r["sha256"] for r in rows})).encode()).hexdigest()
    key=operation_key(input_sha256=identity,operation="normalize_exact_dedup",
                      implementation_sha=implementation_sha,parameters={"format":"jsonl-v1","normalization":"NFC-LF-strip"})
    previous=ledger.lookup(key)
    if previous:
        if previous["state"]!="COMPLETED":
            raise ValueError("Existing claim requires reconciliation")
        artifact=catalog.lookup(previous["output_sha256"])
        if not artifact or artifact["owner"]!="local" or not Path(artifact["locator"]).is_file():
            raise ValueError("Canonical output unavailable")
        return artifact
    if not ledger.claim(key,"local_cpu"):
        raise ValueError("Operation already claimed")
    root=Path(output_root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    target=root/(key+".jsonl")
    digest=hashlib.sha256()
    seen=set()
    size=0
    with target.open("xb") as out:
        for row in sorted(rows,key=lambda r:r["sha256"]):
            p=Path(row["path"])
            if p.is_symlink() or not p.is_file():
                raise ValueError("Input no longer regular")
            with p.open("rb") as stream:
                raw=stream.read(max_bytes+1)
            if len(raw)>max_bytes or hashlib.sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError("Input changed since inspection")
            text=unicodedata.normalize("NFC",raw.decode("utf-8").replace("\r\n","\n").replace("\r","\n")).strip()
            if not text:
                continue
            fingerprint=hashlib.sha256(text.encode()).hexdigest()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            line=(json.dumps({"text":text},ensure_ascii=False,separators=(",",":"))+"\n").encode()
            out.write(line)
            digest.update(line)
            size+=len(line)
        if not seen:
            raise ValueError("No nonempty documents")
        out.flush()
        import os
        os.fsync(out.fileno())
    sha=digest.hexdigest()
    prior=catalog.lookup(sha)
    if prior:
        # Never overwrite canonical content or automatically delete a source.
        if prior["owner"]!="local" or not Path(prior["locator"]).is_file():
            raise ValueError("Canonical output owned elsewhere; reconcile")
        if prior["locator"]!=str(target):
            raise ValueError("Equivalent output already exists; reconcile staged file")
    catalog.register(sha,size,"local",str(target))
    ledger.complete(key,"local_cpu",sha)
    return catalog.lookup(sha)

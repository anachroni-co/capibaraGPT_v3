"""Explicit, resumable removal of verified derived local shards only."""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from .cpu_shards import file_digest
from .worker_lock import worker_lock


class DatasetCleanup:
    def __init__(self,lifecycle,local_root):
        self.lifecycle=lifecycle
        self.catalog=lifecycle.catalog
        self.transfer=lifecycle.transfer
        self.root=Path(local_root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Trusted derived dataset root required")

    def _plan(self,digest):
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
            raise ValueError("Invalid manifest identity")
        row=self.lifecycle.get(digest)
        artifact=self.catalog.lookup(digest)
        destination=f"{self.transfer.root}/{digest}/dataset-manifest.json"
        if not row or row["state"]!="LOCAL_CLEANUP_PENDING" or row["destination"]!=destination or not artifact or artifact["owner"]!="gpfs" or artifact["locator"]!=destination:
            raise ValueError("Confirmed GPFS ownership required")
        p=Path(row["source"])
        if p.name!="dataset-manifest.json" or p.is_symlink() or p.parent.is_symlink() or p.parent.resolve().parent!=self.root or not re.fullmatch(r"[a-f0-9]{64}",p.parent.name):
            raise ValueError("Source outside managed derived dataset root")
        if file_digest(p)!=digest:
            raise ValueError("Local manifest mismatch")
        doc=json.loads(p.read_bytes())
        if doc["schema_version"]!="1.0" or not doc["shards"]:
            raise ValueError("Invalid dataset manifest")
        entries=[]
        for i,e in enumerate(doc["shards"]):
            if e["name"]!=f"shard_{i:05d}.npy" or not re.fullmatch(r"[a-f0-9]{64}",e["sha256"]) or type(e["size_bytes"]) is not int or e["size_bytes"]<1:
                raise ValueError("Invalid shard identity")
            entries.append(e)
        if sum(e["tokens"] for e in entries)!=doc["total_tokens"]:
            raise ValueError("Invalid token inventory")
        expected={e["name"] for e in entries}|{p.name}
        if not {x.name for x in p.parent.iterdir()}<=expected:
            raise ValueError("Unexpected local bundle members")
        # Never remove any separately catalogued physical artifact.
        with closing(sqlite3.connect(self.catalog.path)) as db:
            for e in entries:
                target=p.parent/e["name"]
                if db.execute("SELECT 1 FROM artifacts WHERE owner='local' AND locator=?",(str(target),)).fetchone():
                    raise ValueError("Shard has independent canonical ownership")
        return row,p,entries

    def _verify_remote(self,digest,row,entries):
        destination=str(Path(row["destination"]).parent)
        self.transfer.transport.run(["sh","-c",'test -d "$1" && test ! -L "$1" && test -d "$2" && test ! -L "$2"',"sh",self.transfer.root,destination])
        expected=[(e["name"],e["sha256"]) for e in entries]+[("dataset-manifest.json",digest)]
        actual=self.transfer.transport.run(["find",destination,"-mindepth","1","-maxdepth","1","-printf","%f\\n"]).splitlines()
        if sorted(actual)!=sorted(n for n,_ in expected):
            raise ValueError("Remote inventory mismatch")
        for name,sha in expected:
            if not self.transfer._inspect(f"{destination}/{name}",sha):
                raise ValueError("Remote file missing")

    def _local_files(self,p,entries):
        present=[]
        for e in entries:
            target=p.parent/e["name"]
            if target.is_symlink():
                raise ValueError("Unexpected symlink")
            if not target.exists():
                continue
            if not target.is_file() or target.stat().st_nlink!=1 or target.stat().st_size!=e["size_bytes"] or file_digest(target)!=e["sha256"]:
                raise ValueError("Local shard changed or shared")
            present.append((target,e))
        return present

    def preview(self,digest):
        with worker_lock(self.catalog.path):
            row,p,entries=self._plan(digest)
            present=self._local_files(p,entries)
            return {"digest":digest,"files":len(present),"bytes":sum(e["size_bytes"] for _,e in present),
                    "remote_reverification_required":True,"manifest_retained":True}

    def cleanup(self,digest,*,confirmed=False):
        if confirmed is not True:
            raise ValueError("Explicit cleanup confirmation required")
        with worker_lock(self.catalog.path):
            row,p,entries=self._plan(digest)
            present=self._local_files(p,entries)
            self._verify_remote(digest,row,entries)
            with closing(sqlite3.connect(self.catalog.path)) as db,db:
                db.execute("BEGIN IMMEDIATE")
                current=db.execute("SELECT owner,locator FROM artifacts WHERE sha256=?",(digest,)).fetchone()
                if current!=("gpfs",row["destination"]):
                    raise ValueError("Ownership changed")
                for target,e in present:
                    if target.is_symlink() or not target.is_file() or target.stat().st_nlink!=1 or file_digest(target)!=e["sha256"]:
                        raise ValueError("Local shard changed before cleanup")
                    target.unlink()
                if db.execute("UPDATE dataset_handoffs SET state='COMPLETED',updated_at=CURRENT_TIMESTAMP WHERE digest=? AND state='LOCAL_CLEANUP_PENDING'",(digest,)).rowcount!=1:
                    raise ValueError("Handoff changed")
            return {"digest":digest,"state":"COMPLETED","removed_files":len(present),"manifest_retained":True}

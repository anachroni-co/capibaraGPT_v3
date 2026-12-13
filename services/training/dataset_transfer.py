"""Verified staging of immutable dataset bundles; no ownership changes."""
import re
from pathlib import Path,PurePosixPath
from .cpu_shards import file_digest,verify_dataset


class DatasetTransfer:
    def __init__(self,catalog,transport,remote_root):
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+",remote_root) or ".." in PurePosixPath(remote_root).parts:
            raise ValueError("Trusted absolute GPFS root required")
        self.catalog=catalog
        self.transport=transport
        self.root=remote_root.rstrip("/")

    def _inspect(self,path,expected):
        result=self.transport.run(["sh","-c",
            'if [ -L "$1" ]; then exit 2; fi; if [ ! -e "$1" ]; then printf missing; exit 0; fi; test -f "$1" || exit 2; sha256sum -- "$1"',
            "sh",path]).strip()
        if result=="missing":
            return False
        if result.split()[0:1]!=[expected]:
            raise ValueError("Remote file digest conflict")
        return True

    def stage(self,digest, *, verify_only=False):
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
            raise ValueError("Invalid manifest digest")
        artifact=self.catalog.lookup(digest)
        if not artifact or artifact["owner"]!="local":
            raise ValueError("Local canonical dataset required")
        manifest_path=Path(artifact["locator"])
        if manifest_path.is_symlink() or file_digest(manifest_path)!=digest:
            raise ValueError("Manifest integrity mismatch")
        manifest=verify_dataset(manifest_path)
        destination=f"{self.root}/{digest}"
        if verify_only:
            self.transport.run(["sh","-c",'test -d "$1" && test ! -L "$1" && test -d "$2" && test ! -L "$2"',"sh",self.root,destination])
        else:
            self.transport.run(["sh","-c",'test -d "$1" && test ! -L "$1" && (mkdir -m 700 -- "$2" || test -d "$2") && test ! -L "$2"',"sh",self.root,destination])
        entries=[(e["name"],e["sha256"]) for e in manifest["shards"]]+[("dataset-manifest.json",digest)]
        uploaded=0
        for name,sha in entries:
            target=f"{destination}/{name}"
            if not self._inspect(target,sha):
                if verify_only:
                    raise ValueError("Remote file missing during handoff")
                self.transport.upload_file_new(target,manifest_path.parent/name)
                uploaded+=1
                if not self._inspect(target,sha):
                    raise ValueError("Uploaded file missing")
        # Reject unexpected files/directories, including extra token shards.
        actual=self.transport.run(["find",destination,"-mindepth","1","-maxdepth","1","-printf","%f\\n"]).splitlines()
        if sorted(actual)!=sorted(name for name,_ in entries):
            raise ValueError("Remote inventory mismatch")
        # Full final verification, independent of earlier per-file checks.
        for name,sha in entries:
            if not self._inspect(f"{destination}/{name}",sha):
                raise ValueError("Remote file missing after staging")
        return {"manifest_sha256":digest,"remote_manifest":f"{destination}/dataset-manifest.json",
                "verified":True,"uploaded_files":uploaded,"owner":"local","cleanup_authorized":False}

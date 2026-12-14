"""Read-only clients for the designated private scientific registry."""
import argparse
import base64
import hashlib
import json
import os
import re
import httpx
from .registry_versions import validate_manifest,manifest_data
from .registry_export import canonical_bytes

BASE="https://api.github.com/repos/anachroni-co/capibara-training-registry"


def read_snapshot(client,token,experiment,digest):
    if not re.fullmatch(r"[a-f0-9]{32}",experiment) or not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise ValueError("Invalid snapshot identity")
    headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
             "X-GitHub-Api-Version":"2022-11-28"}
    def get(path="",**kwargs):
        response=client.get(BASE+path,headers=headers,**kwargs)
        response.raise_for_status()
        return response.json()
    repo=get()
    if repo.get("private") is not True or repo.get("full_name")!="anachroni-co/capibara-training-registry":
        raise ValueError("Unexpected registry destination")
    commit=get("/git/ref/heads/main")["object"]["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}",commit):
        raise ValueError("Invalid commit")
    item=get(f"/contents/experiments/{experiment}/snapshots/{digest}.json",params={"ref":commit})
    if item.get("type")!="file" or item.get("encoding")!="base64" or type(item.get("size")) is not int or not 0<item["size"]<=1024*1024:
        raise ValueError("Unsupported snapshot")
    raw=base64.b64decode(item["content"].replace("\n",""),validate=True)
    if len(raw)!=item["size"] or hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("Snapshot integrity mismatch")
    manifest=validate_manifest(json.loads(raw))
    if manifest.experiment_id!=experiment or canonical_bytes(manifest_data(manifest))!=raw:
        raise ValueError("Snapshot identity mismatch")
    return {"commit":commit,"sha256":digest,"manifest":manifest_data(manifest)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("digest")
    args=parser.parse_args()
    token=os.environ.get("CAPIBARA_REGISTRY_READ_TOKEN")
    if not token:
        parser.error("Configure a read-only registry credential")
    with httpx.Client(timeout=20,follow_redirects=False,trust_env=False) as client:
        try:
            result=read_snapshot(client,token,args.experiment,args.digest)
        except Exception:
            parser.exit(1,"Snapshot unavailable or invalid\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

"""Small runtime provenance records; no dataset copies, environment dumps or secrets."""
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from dataclasses import asdict
from pathlib import Path


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_identity(repo):
    def git(*args):
        return subprocess.run(["git","-C",str(repo),*args],check=True,
                              capture_output=True,text=True,timeout=10).stdout.strip()
    try:
        sha=git("rev-parse","HEAD")
        if not re.fullmatch(r"[a-f0-9]{40}",sha):
            raise ValueError("Unexpected revision")
        dirty=bool(git("status","--porcelain","--untracked-files=normal"))
        return {"sha":sha,"worktree_clean":not dirty}
    except (OSError,ValueError,subprocess.SubprocessError):
        return {"sha":None,"worktree_clean":None}


def collect_runtime(*,repo,cfg,dataset_sha256,model_config,process_count,
                    local_devices,global_devices,device_kinds,tokenizer_sha256=None):
    if not re.fullmatch(r"[a-f0-9]{64}",dataset_sha256):
        raise ValueError("Invalid dataset fingerprint")
    if tokenizer_sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}",tokenizer_sha256):
        raise ValueError("Invalid encoding digest")
    versions={}
    for name in ("jax","jaxlib","flax","optax","orbax-checkpoint","numpy"):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name]=None
    # Paths and environmental credentials deliberately excluded.
    specification={k:v for k,v in asdict(cfg).items()
                   if k not in {"dataset_dir","checkpoint_dir","restore_checkpoint","dataset_manifest_sha256"}}
    runtime={"python":platform.python_version(),"packages":versions,
             "platform":cfg.platform,"process_count":process_count,
             "local_devices":local_devices,"global_devices":global_devices,
             "device_kinds":sorted(set(device_kinds))}
    record={"schema_version":"1.0","source":source_identity(repo),
            "dataset_sha256":dataset_sha256,"dataset_digest_scope":"selected_token_shards_v1",
            "tokenizer_sha256":tokenizer_sha256,"runtime":runtime,"runtime_sha256":digest(runtime),
            "specification":specification,"model_config_sha256":digest(model_config),
            "provenance_status":"runtime_observed_not_attested"}
    if cfg.dataset_manifest_sha256 is not None:
        if tokenizer_sha256 is None:
            raise ValueError("Managed dataset requires declared encoding identity")
        record.update(schema_version="1.1",dataset_manifest_sha256=cfg.dataset_manifest_sha256)
    return record


def emit_runtime(record,stream):
    """Emit one bounded record into the existing scheduler stdout stream."""
    line=canonical({"kind":"runtime_provenance","record":record,"sha256":digest(record)})
    if len(line)>16384:
        raise ValueError("Provenance record exceeds size limit")
    print(line.decode(),file=stream,flush=True)

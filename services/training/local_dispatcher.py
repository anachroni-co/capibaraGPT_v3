"""One-shot dispatcher for explicitly queued local operations."""
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from .local_database import configured_database
from .cpu_queue import configured_cpu_queue
from .dataset_queue import DatasetQueue
from .dataset_lifecycle import DatasetLifecycle
from .dataset_transfer import DatasetTransfer
from .native_inputs import NativeInputs
from .runtime_transfer import configured_runtime_queue
from .connectivity import Connectivity, GuardedTransport
from training.hpc.remote.ssh_client import SSHClient


def pending(path, enabled):
    """Fail closed across all queues on unresolved work."""
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN")
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("cpu_tasks","dataset_tasks","runtime_tasks"):
            if table in tables and db.execute(f"SELECT 1 FROM {table} WHERE state IN ('RUNNING','UNCERTAIN') LIMIT 1").fetchone():
                return {"state":"BLOCKED","queue":table}
        for table in ("dataset_tasks","runtime_tasks","cpu_tasks"):
            if table in enabled and table in tables and db.execute(f"SELECT 1 FROM {table} WHERE state='QUEUED' LIMIT 1").fetchone():
                return {"state":"QUEUED","queue":table}
    return {"state":"IDLE"}


def dispatch(queues,path):
    decision=pending(path,queues)
    if decision["state"]!="QUEUED":
        return decision
    ident=queues[decision["queue"]].run_one()
    return {"state":"COMPLETED" if ident is not None else "IDLE","queue":decision["queue"],"task_id":ident}


def main():
    if os.environ.get('CAPIBARA_CODESPACES_CLIENT')=='1' or os.environ.get('CODESPACES')=='true':
        raise RuntimeError('Operational dispatcher disabled in Codespaces')
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    _,_,ledger,catalog=configured_database(cfg)
    queues={}
    cpu=configured_cpu_queue(cfg,ledger,catalog)
    if cpu is not None:
        queues["cpu_tasks"]=cpu
    policy=Connectivity(catalog.path)
    if cfg.get("managed_dataset_root") and policy.enabled():
        lifecycle=DatasetLifecycle(catalog,DatasetTransfer(catalog,GuardedTransport(SSHClient(cfg.get("transfer_ssh_alias",cfg["ssh_alias"])),policy),cfg["managed_dataset_root"]))
        queues["dataset_tasks"]=DatasetQueue(lifecycle)
    if policy.enabled():
        runtime = configured_runtime_queue(cfg, NativeInputs(catalog.path), policy)
        if runtime is not None:
            queues["runtime_tasks"] = runtime
    # A specific, persisted recovery authorization is the only exception
    # to the ordinary unresolved-queue block.
    if "dataset_tasks" in queues:
        with closing(sqlite3.connect(catalog.path)) as db:
            requested=db.execute("SELECT 1 FROM dataset_resume_requests LIMIT 1").fetchone()
        if requested:
            ident=queues["dataset_tasks"].dispatch_resume(policy)
            print(json.dumps({"state":"COMPLETED" if ident is not None else "IDLE","task_id":ident}))
            return
    print(json.dumps(dispatch(queues,catalog.path)))


if __name__=="__main__":
    main()

"""Explicit local worker entry point: python -m services.training.dataset_worker."""
import argparse
import json
import os
from pathlib import Path
from training.hpc.remote.ssh_client import SSHClient
from .local_database import configured_database
from .dataset_transfer import DatasetTransfer
from .dataset_lifecycle import DatasetLifecycle
from .dataset_queue import DatasetQueue


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--reconcile-committed',type=int)
    modes.add_argument('--resume-interrupted',type=int)
    parser.add_argument('--confirm-remote-stopped',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    _,_,_,catalog=configured_database(cfg)
    lifecycle=DatasetLifecycle(catalog,DatasetTransfer(catalog,SSHClient(cfg["ssh_alias"]),cfg["managed_dataset_root"]))
    queue=DatasetQueue(lifecycle)
    if args.reconcile_committed is not None:
        result=queue.reconcile_committed(args.reconcile_committed)
    elif args.resume_interrupted is not None:
        result=queue.resume_interrupted(args.resume_interrupted,remote_stopped=args.confirm_remote_stopped)
    else:
        result=queue.run_one()
    print(json.dumps({"completed_task_id":result}))


if __name__=="__main__":
    main()

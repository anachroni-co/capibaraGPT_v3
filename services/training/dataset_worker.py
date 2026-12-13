"""Explicit local worker entry point: python -m services.training.dataset_worker."""
import json
import os
from pathlib import Path
from training.hpc.remote.ssh_client import SSHClient
from .local_database import configured_database
from .dataset_transfer import DatasetTransfer
from .dataset_lifecycle import DatasetLifecycle
from .dataset_queue import DatasetQueue


def main():
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    _,_,_,catalog=configured_database(cfg)
    lifecycle=DatasetLifecycle(catalog,DatasetTransfer(catalog,SSHClient(cfg["ssh_alias"]),cfg["managed_dataset_root"]))
    print(json.dumps({"completed_task_id":DatasetQueue(lifecycle).run_one()}))


if __name__=="__main__":
    main()

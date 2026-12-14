"""Process one explicitly queued CPU preparation request."""
import json
import os
from pathlib import Path
from .local_database import configured_database
from .cpu_queue import configured_cpu_queue


def main():
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    _,_,ledger,catalog=configured_database(cfg)
    queue=configured_cpu_queue(cfg,ledger,catalog)
    if queue is None:
        raise ValueError("CPU preparation disabled")
    print(json.dumps({"completed_task_id":queue.run_one()}))


if __name__=="__main__":
    main()

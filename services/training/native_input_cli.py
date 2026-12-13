"""Register files selected by the native desktop, through stdin only."""
import json
import os
import sys
from pathlib import Path
from .local_database import configured_database
from .native_inputs import NativeInputs


def main():
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    if not cfg.get("cpu_preparation"):
        raise ValueError("CPU preparation disabled")
    _,_,_,catalog=configured_database(cfg)
    request=json.loads(sys.stdin.buffer.read(1024*1024+1))
    if set(request)!={"kind","paths"} or not isinstance(request["paths"],list) or any(not isinstance(p,str) for p in request["paths"]):
        raise ValueError("Invalid native selection")
    print(json.dumps({"ids":NativeInputs(catalog.path).register(request["kind"],request["paths"])}))


if __name__=="__main__":
    main()

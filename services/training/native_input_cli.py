"""Register files selected by the native desktop, through stdin only."""
import json
import os
import sys
from pathlib import Path
from .local_database import configured_database
from .native_inputs import NativeInputs


def main():
    cfg=json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    raw = sys.stdin.buffer.read(1024*1024+1)
    if len(raw) > 1024*1024:
        raise ValueError("Native selection too large")
    request=json.loads(raw)
    if not isinstance(request, dict) or set(request)!={"kind","paths"} or not isinstance(request["paths"],list) or any(not isinstance(p,str) for p in request["paths"]):
        raise ValueError("Invalid native selection")
    if request["kind"] not in ("document", "model", "wheelhouse", "source"):
        raise ValueError("Unknown input kind")
    if request["kind"] in ("document", "model") and not cfg.get("cpu_preparation"):
        raise ValueError("CPU preparation disabled")
    _,_,_,catalog=configured_database(cfg)
    print(json.dumps({"ids":NativeInputs(catalog.path).register(request["kind"],request["paths"])}))


if __name__=="__main__":
    main()

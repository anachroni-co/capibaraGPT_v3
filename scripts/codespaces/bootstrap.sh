#!/bin/bash
set -euo pipefail
# No controller, SSH, worker, GPU runtime or persistent operational DB.
python -m pip install -r requirements-training-api.txt numpy==2.2.6 sentencepiece==0.2.1 pytest
python -m pip check
echo "CPU development client ready. No services started."

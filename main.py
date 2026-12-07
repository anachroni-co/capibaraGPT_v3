#!/usr/bin/env python3
"""
CapibaraGPT v3 - backward-compatible entry point.

The implementation lives in ``capibara.system`` so that it ships with the
installed package (the ``capibara`` CLI imports it from there).
"""

import asyncio
import sys

from capibara.system import (  # noqa: F401  (re-exported for "from main import ...")
    CapibaraGPT,
    HealthStatus,
    SystemConfig,
    __version__,
    main,
    run_demo,
)

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

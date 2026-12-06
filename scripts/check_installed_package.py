#!/usr/bin/env python3
"""Smoke-test an installed ``capibara`` distribution (wheel).

Run it from a directory OUTSIDE the repository, against an environment where
the built wheel has been installed (``pip install "dist/*.whl[api]"``), so
that imports resolve to the installed package and not to the source tree.

It checks two things:

1. A short list of entry-point modules must import.
2. Every module shipped in the wheel is imported. A module may fail because
   an optional dependency is missing (jax, torch, ...) or because of a bug in
   the module itself; those are reported but not fatal. What IS fatal is a
   module that needs a first-party folder of the repository that was not
   packaged (e.g. ``prompts`` or ``main``): that is a packaging bug.

Usage:
    python /path/to/repo/scripts/check_installed_package.py /path/to/repo
"""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import logging
import sys
from collections import Counter
from pathlib import Path

DIST_NAME = "capibara"

# Modules that must import in a plain install with the [api] extra.
REQUIRED_MODULES = [
    "capibara",
    "capibara.cli",
    "capibara.system",
    "capibara.mvp_api",
    "capibara.pipeline",
    "core.inference",
]


def _first_party_names(repo_root: Path) -> set[str]:
    """Top-level importable names that exist in the repository."""
    names = set()
    for entry in repo_root.iterdir():
        if entry.name.startswith((".", "_")):
            continue
        if entry.is_dir() and (entry / "__init__.py").exists():
            names.add(entry.name)
        elif entry.suffix == ".py":
            names.add(entry.stem)
    return names


def _shipped_modules() -> list[str]:
    files = metadata.files(DIST_NAME) or []
    modules = set()
    for f in files:
        path = str(f)
        if not path.endswith(".py") or ".dist-info/" in path:
            continue
        name = path[:-3].replace("/", ".")
        modules.add(name.removesuffix(".__init__"))
    return sorted(modules)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    repo_root = Path(sys.argv[1]).resolve()
    if Path.cwd().resolve() == repo_root:
        print("Run this from outside the repository so imports use the installed package.")
        return 2

    logging.disable(logging.CRITICAL)  # many modules log noisy warnings on import
    version = metadata.version(DIST_NAME)
    print(f"Checking installed {DIST_NAME} {version}")

    errors: list[str] = []

    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - report any failure
            errors.append(f"required module {name} failed: {type(exc).__name__}: {exc}")

    first_party = _first_party_names(repo_root)
    stats: Counter[str] = Counter()
    optional_missing: Counter[str] = Counter()
    for name in _shipped_modules():
        try:
            importlib.import_module(name)
            stats["ok"] += 1
        except ModuleNotFoundError as exc:
            top = (exc.name or "").split(".")[0]
            if top in first_party and importlib.util.find_spec(top) is None:
                errors.append(f"{name} needs '{top}', which is in the repo but not in the package")
            else:
                optional_missing[top or "?"] += 1
            stats["missing dependency"] += 1
        except BaseException:  # noqa: BLE001 - module bugs are reported, not fatal
            stats["other error"] += 1

    print(f"Shipped modules: {sum(stats.values())} ({dict(stats)})")
    if optional_missing:
        print("Missing (optional or broken) imports:", dict(optional_missing.most_common()))

    if errors:
        print("\nPackaging errors:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("OK: no packaging errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())

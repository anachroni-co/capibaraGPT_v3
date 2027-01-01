"""Explicit trusted-local import and offline recommendation; no runtime activation."""
import argparse
import json
from pathlib import Path

from models.scan_profile_catalog import MAX_REPORT_BYTES, ScanProfileCatalog, read_json


def read_bounded(path):
    with path.open("rb") as handle:
        return handle.read(MAX_REPORT_BYTES + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Local control-plane SQLite file")
    actions = parser.add_subparsers(dest="action", required=True)
    ingest = actions.add_parser("import", help="Import one reviewed local benchmark report")
    ingest.add_argument("report", type=Path)
    recommend = actions.add_parser("recommend", help="Use a fresh exact target description")
    recommend.add_argument("target", type=Path)
    args = parser.parse_args()
    catalog = ScanProfileCatalog(args.db)
    try:
        if args.action == "import":
            result = {"inserted": catalog.import_report(read_bounded(args.report))}
        else:
            result = catalog.recommend(read_json(read_bounded(args.target)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

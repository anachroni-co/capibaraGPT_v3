"""Offline CLI for a trusted operator or isolated CI; never connects to compute."""
import argparse
import json
from pathlib import Path
from .evolution import checkpoint, from_snapshot, request, selection


def read(path):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Duplicate JSON field")
            result[k] = v
        return result
    with Path(path).open() as stream:
        return json.load(stream, object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    bind = subs.add_parser("bind")
    bind.add_argument("checkpoint")
    bind.add_argument("snapshot")
    plan = subs.add_parser("plan")
    plan.add_argument("checkpoint")
    plan.add_argument("protocol")
    plan.add_argument("target", choices=("marenostrum5", "google_tpu"))
    plan.add_argument("--minutes", type=int, required=True)
    plan.add_argument("--devices", type=int, required=True)
    rank = subs.add_parser("rank")
    rank.add_argument("records")
    rank.add_argument("protocol")
    rank.add_argument("evidence")
    rank.add_argument("approved_digests")
    rank.add_argument("snapshots")
    args = parser.parse_args()
    if args.command == "bind":
        result = {"id": from_snapshot(read(args.checkpoint), read(args.snapshot))}
    elif args.command == "plan":
        record = read(args.checkpoint)
        result = request(checkpoint(record), record, read(args.protocol), args.target,
                         args.minutes, args.devices)
    else:
        result = selection(read(args.records), read(args.protocol), read(args.evidence),
                           frozenset(read(args.approved_digests)), read(args.snapshots))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Offline CLI for a trusted operator or isolated CI; never connects to compute."""
import argparse
import json
from pathlib import Path
from .evolution import checkpoint, from_snapshot, request, selection
from .evolution_store import EvolutionStore
from .evolution_queue import EvaluationQueue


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
    for name, fields in (
        ("register", ("records", "snapshots")),
        ("approve", ("protocol", "request", "report", "approved_digest")),
        ("rank-stored", ("protocol", "receipts", "snapshots")),
        ("rank-verified", ("protocol", "receipts", "snapshots")),
        ("rank-attested", ("protocol", "receipts", "snapshots")),
        ("bind-job", ("protocol", "request", "scheduler_id", "reviewed_dispatch_digest")),
        ("history", ("ranking_id",)),
        ("queue-add", ("protocol", "request", "manifest", "priority")),
        ("queue-list", ()),
        ("queue-cancel", ("request_id",)),
    ):
        command = subs.add_parser(name)
        command.add_argument("database")
        for field in fields:
            command.add_argument(field)
    args = parser.parse_args()
    if args.command == "bind":
        result = {"id": from_snapshot(read(args.checkpoint), read(args.snapshot))}
    elif args.command == "plan":
        record = read(args.checkpoint)
        result = request(checkpoint(record), record, read(args.protocol), args.target,
                         args.minutes, args.devices)
    elif args.command == "rank":
        result = selection(read(args.records), read(args.protocol), read(args.evidence),
                           frozenset(read(args.approved_digests)), read(args.snapshots))
    else:
        store = EvolutionStore(args.database)
        if args.command == "register":
            result = {"registered": store.register(read(args.records), read(args.snapshots))}
        elif args.command == "approve":
            result = {"receipt": store.approve(read(args.protocol), read(args.request),
                                               read(args.report), args.approved_digest)}
        elif args.command == "bind-job":
            result = {"binding": store.bind_evaluation_job(read(args.protocol), read(args.request),
                                                          args.scheduler_id, args.reviewed_dispatch_digest)}
        elif args.command in ("rank-stored", "rank-verified", "rank-attested"):
            result = store.rank(read(args.protocol), read(args.receipts), read(args.snapshots),
                                verify_files=args.command != "rank-stored",
                                require_scheduler=args.command == "rank-attested")
        elif args.command == "queue-add":
            result = {"request": EvaluationQueue(store).enqueue(read(args.protocol), read(args.request),
                                                                read(args.manifest), int(args.priority))}
        elif args.command == "queue-list":
            result = EvaluationQueue(store).list()
        elif args.command == "queue-cancel":
            EvaluationQueue(store).cancel(args.request_id)
            result = {"cancelled": args.request_id}
        else:
            result = store.history(args.ranking_id)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

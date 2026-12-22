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


def rank_registered(path, spec, selected):
    from .evolution import protocol, require
    from .evolution_registry import EvolutionRegistry
    from .evolution_journal import EvidenceJournal
    from .evolution_evidence import runtime_selection
    records, snapshots = EvolutionRegistry(path).inventory()
    approved = EvidenceJournal(path).approved()
    require(type(selected) is dict, "Explicit checkpoint-to-bundle mapping required")
    bundles = {}
    for checkpoint_id, bundle_id in selected.items():
        require(bundle_id in approved, "Bundle not actively approved")
        bundle = approved[bundle_id]
        require(bundle["request"]["checkpoint"] == checkpoint_id, "Bundle checkpoint mismatch")
        require(bundle["request"]["protocol"] == protocol(spec), "Bundle protocol mismatch")
        bundles[checkpoint_id] = bundle
    return runtime_selection(records, spec, bundles, set(selected.values()), snapshots)


def main(argv=None):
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
    strict = subs.add_parser("rank-registered", help="Rank explicitly selected active approvals")
    strict.add_argument("database")
    strict.add_argument("protocol")
    strict.add_argument("selected_bundles")
    review = subs.add_parser("stage-descriptor", help="Stage locally reviewed checkpoint metadata without a snapshot")
    review.add_argument("database")
    review.add_argument("descriptor")
    queue = subs.add_parser("queue-add", help="Register reviewed benchmark manifest and request")
    for arg in ("database", "protocol", "request", "manifest"):
        queue.add_argument(arg)
    queue.add_argument("priority", type=int, nargs="?", default=50)
    queue_list = subs.add_parser("queue-list")
    queue_list.add_argument("database")
    queue_cancel = subs.add_parser("queue-cancel")
    queue_cancel.add_argument("database")
    queue_cancel.add_argument("request_id")
    mp = subs.add_parser("migration-preview", help="Read-only review of legacy database and exact snapshots")
    mp.add_argument("source")
    mp.add_argument("snapshots")
    mc = subs.add_parser("migration-copy", help="Create a new offline runtime database; never replace the source")
    mc.add_argument("source")
    mc.add_argument("destination")
    mc.add_argument("snapshots")
    mc.add_argument("--reviewed-digest", required=True)
    args = parser.parse_args(argv)
    if args.command == "bind":
        result = {"id": from_snapshot(read(args.checkpoint), read(args.snapshot))}
    elif args.command == "plan":
        record = read(args.checkpoint)
        result = request(checkpoint(record), record, read(args.protocol), args.target,
                         args.minutes, args.devices)
    elif args.command == "stage-descriptor":
        from .evolution_monitor import ReviewedDescriptors
        result = {"staged": ReviewedDescriptors(args.database).stage(read(args.descriptor))}
    elif args.command.startswith("queue-"):
        from .evolution_registry import EvolutionRegistry
        from .evolution_queue import EvaluationQueue
        queue = EvaluationQueue(EvolutionRegistry(args.database))
        if args.command == "queue-add":
            result = {"request_id": queue.enqueue(read(args.protocol), read(args.request),
                                                   read(args.manifest), args.priority)}
        elif args.command == "queue-list":
            result = {"items": queue.list()}
        else:
            queue.cancel(args.request_id)
            result = {"cancelled": args.request_id}
    elif args.command == "migration-preview":
        from .evolution_migration import preview
        result = preview(args.source, read(args.snapshots))
    elif args.command == "migration-copy":
        from .evolution_migration import migrate_copy
        result = migrate_copy(args.source, args.destination, read(args.snapshots), args.reviewed_digest)
    elif args.command == "rank-registered":
        result = rank_registered(args.database, read(args.protocol), read(args.selected_bundles))
    else:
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

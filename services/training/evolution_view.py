"""Read-only Evolution projections for the trusted local Studio controller."""
from collections import defaultdict

from . import evolution as e
from .evolution_cli import rank_registered
from .evolution_journal import EvidenceJournal
from .evolution_registry import EvolutionRegistry


class EvolutionView:
    def __init__(self, path):
        # The factory supplies the canonical Studio DB, never a request parameter.
        self.registry = EvolutionRegistry(path)
        self.journal = EvidenceJournal(path)

    def checkpoints(self, limit=50, offset=0):
        e.require(type(limit) is int and 1 <= limit <= 100, "Invalid page size")
        e.require(type(offset) is int and offset >= 0, "Invalid offset")
        records, snapshots = self.registry.inventory()
        nodes, roots = e.lineage(records)
        approvals = defaultdict(list)
        approved, protocols = self.journal.approved_with_protocols()
        for bundle_id, bundle in approved.items():
            request = bundle["request"]
            approvals[request["checkpoint"]].append({
                "digest": bundle_id, "protocol": request["protocol"],
                "target": request["target"],
            })
        result = []
        for ident in sorted(nodes)[offset:offset + limit]:
            record = nodes[ident]
            e.from_snapshot(record, snapshots[record["snapshot"]])
            result.append({
                "id": ident, "descriptor": record, "roots": sorted(roots[ident]),
                "approved_bundles": approvals[ident],
            })
        visible_protocols = {item["protocol"] for row in result for item in row["approved_bundles"]}
        return {"version": 1, "total": len(nodes), "limit": limit, "offset": offset,
                "checkpoints": result,
                "protocols": {ident: protocols[ident] for ident in sorted(visible_protocols)}, "promotion_authorized": False,
                "submission_authorized": False}

    def rank(self, payload):
        """Return a preview from explicitly selected active approvals only."""
        e.fields(payload, "protocol selected_bundles")
        spec, selected = payload["protocol"], payload["selected_bundles"]
        e.protocol(spec)
        # Bound quadratic candidate generation on the local HTTP service.
        e.require(type(selected) is dict and len(selected) <= 100,
                  "Select at most 100 explicit bundles")
        for checkpoint_id, bundle_id in selected.items():
            e.hex_id(checkpoint_id)
            e.hex_id(bundle_id)
        ranking = rank_registered(self.registry.path, spec, selected)
        return {"version": 1, "ranking": ranking, "promotion_authorized": False,
                "submission_authorized": False}

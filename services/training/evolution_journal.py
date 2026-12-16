"""Local evidence journal; operator-only approval boundary, not authentication."""
import json
import sqlite3
from contextlib import closing
from services.training import evolution as e
from services.training.evolution_registry import encode
from services.training.evolution_evidence import verify_bundle


def require_completed(db, request_id):
    # The manual journal has no scheduler dependency until managed claims exist.
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_execution_claims'").fetchone():
        from services.training.evolution_execution import require_completed as managed_gate
        managed_gate(db, request_id)


class EvidenceJournal:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_bundles (
                id TEXT PRIMARY KEY, request_id TEXT NOT NULL, payload TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evolution_decisions (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, bundle TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('approve','revoke')),
                actor TEXT NOT NULL, reason TEXT NOT NULL,
                created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def _load(self, db, bundle):
        request_id = e.digest(bundle["request"])
        row = db.execute("""SELECT r.payload,r.protocol,c.descriptor
            FROM evolution_requests r JOIN evolution_checkpoints c ON c.id=r.checkpoint
            WHERE r.id=?""", (request_id,)).fetchone()
        e.require(row is not None, "Request not registered")
        job, spec, node = map(json.loads, row)
        e.require(job == bundle["request"], "Stored request mismatch")
        # Dispatch-managed requests must use their persisted scheduler receipt.
        # Older manually imported evidence remains supported only if no dispatch exists.
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_execution_claims'").fetchone():
            receipt = db.execute("SELECT state,target,job_id FROM evolution_execution_claims WHERE request_id=?",
                                 (request_id,)).fetchone()
            if receipt is not None:
                e.require(receipt == ("SUBMITTED", job["target"], bundle["report"]["job_id"]),
                          "Evaluation receipt not confirmed for this request")
        # Structural validation only; this does not approve the bundle.
        verify_bundle(node, spec, bundle, {e.digest(bundle)})
        return request_id, spec

    def receive(self, bundle):
        ident = e.digest(bundle)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            request_id, _ = self._load(db, bundle)
            prior = db.execute("SELECT payload FROM evolution_bundles WHERE id=?", (ident,)).fetchone()
            if prior:
                e.require(prior[0] == encode(bundle), "Stored bundle mismatch")
                return ident, False
            db.execute("INSERT INTO evolution_bundles VALUES (?,?,?)", (ident, request_id, encode(bundle)))
            return ident, True

    def decide(self, ident, decision, *, actor, reason):
        """Trusted operator entry point; never expose to evaluator credentials."""
        e.hex_id(ident)
        e.require(decision in ("approve","revoke"), "Invalid decision")
        for value in (actor, reason):
            e.require(type(value) is str and 0 < len(value.strip()) <= 512 and len(value) <= 512,
                      "Invalid decision attribution")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM evolution_bundles WHERE id=?", (ident,)).fetchone()
            e.require(row is not None, "Unknown bundle")
            bundle = json.loads(row[0])
            e.require(e.digest(bundle) == ident, "Stored bundle mismatch")
            request_id, _ = self._load(db, bundle)
            if decision == "approve":
                require_completed(db, request_id)
            prior = db.execute("SELECT decision FROM evolution_decisions WHERE bundle=? ORDER BY sequence DESC LIMIT 1",
                               (ident,)).fetchone()
            e.require(decision != "revoke" or (prior and prior[0] == "approve"), "No active approval")
            e.require(not prior or prior[0] != decision, "Decision already active")
            return db.execute("INSERT INTO evolution_decisions(bundle,decision,actor,reason) VALUES (?,?,?,?)",
                              (ident,decision,actor,reason)).lastrowid

    def approved(self):
        """Return active, revalidated bundles keyed by digest, not checkpoint."""
        return self.approved_with_protocols()[0]

    def approved_with_protocols(self):
        """Return active bundles and canonical protocol objects from the same read."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            rows = db.execute("""SELECT b.id,b.payload FROM evolution_bundles b
                JOIN evolution_decisions d ON d.bundle=b.id
                WHERE d.sequence=(SELECT MAX(x.sequence) FROM evolution_decisions x WHERE x.bundle=b.id)
                AND d.decision='approve' ORDER BY b.id""").fetchall()
            result, protocols = {}, {}
            for ident, raw in rows:
                bundle = json.loads(raw)
                e.require(e.digest(bundle) == ident, "Stored bundle mismatch")
                request_id, spec = self._load(db, bundle)
                require_completed(db, request_id)
                protocols[e.protocol(spec)] = spec
                result[ident] = bundle
            return result, protocols

    def history(self, ident):
        e.hex_id(ident)
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT * FROM evolution_decisions WHERE bundle=? ORDER BY sequence", (ident,))]

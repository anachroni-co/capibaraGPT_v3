"""Offline migration of the two known legacy journals into a new local file."""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from .local_database import open_local_database

EXPERIMENT_TABLES = ("experiments", "attempts")
SUBMISSION_TABLES = ("submissions", "reservations", "submission_events",
                     "recovery_reservations", "recovery_receipts")


def migrate(experiments, submissions, destination):
    """Stop ALL controllers before invoking. Originals are opened read-only."""
    sources = [Path(p).expanduser().resolve(strict=True) for p in (experiments, submissions)]
    dest = Path(destination).expanduser().resolve()
    if sources[0] == sources[1] or dest in sources:
        raise ValueError("Require two distinct sources and a new destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation; never overwrite a database or silently reset a budget.
    fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        open_local_database(dest)
        with closing(sqlite3.connect(dest)) as db, db:
            for alias, source in zip(("exp", "sub"), sources):
                db.execute(f"ATTACH DATABASE ? AS {alias}", (source.as_uri()+"?mode=ro",))
                if db.execute(f"PRAGMA {alias}.integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Source integrity check failed")
            db.execute("BEGIN IMMEDIATE")
            for alias, tables in (("exp",EXPERIMENT_TABLES),("sub",SUBMISSION_TABLES)):
                existing = {r[0] for r in db.execute(f"SELECT name FROM {alias}.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
                if existing != set(tables):
                    raise ValueError("Unexpected or unsupported legacy schema; manual migration required")
                for table in tables:
                    cols = [r[1] for r in db.execute(f"PRAGMA main.table_info({table})")]
                    source_cols = [r[1] for r in db.execute(f"PRAGMA {alias}.table_info({table})")]
                    if cols != source_cols:
                        raise ValueError(f"Schema mismatch: {table}")
                    db.execute(f"INSERT INTO main.{table} SELECT * FROM {alias}.{table}")
                    if db.execute(f"SELECT COUNT(*) FROM main.{table}").fetchone() != db.execute(f"SELECT COUNT(*) FROM {alias}.{table}").fetchone():
                        raise ValueError("Row count mismatch")
            # Refuse orphaned or contradictory receipts; preserve unresolved claims.
            checks = (
                "SELECT 1 FROM submissions s LEFT JOIN experiments e ON e.id=s.experiment_id WHERE e.id IS NULL OR (e.job_id IS NOT NULL AND e.job_id IS NOT s.job_id)",
                "SELECT 1 FROM experiments e LEFT JOIN submissions s ON s.experiment_id=e.id WHERE e.job_id IS NOT NULL AND (s.job_id IS NULL OR e.job_id IS NOT s.job_id)",
                "SELECT 1 FROM recovery_receipts r LEFT JOIN recovery_reservations v ON v.experiment_id=r.experiment_id AND v.attempt=r.attempt WHERE v.experiment_id IS NULL",
                "SELECT 1 FROM attempts a LEFT JOIN experiments e ON e.id=a.experiment_id WHERE e.id IS NULL",
                "SELECT 1 FROM reservations r LEFT JOIN submissions s ON s.experiment_id=r.experiment_id WHERE s.experiment_id IS NULL",
                "SELECT 1 FROM attempts a LEFT JOIN recovery_receipts r ON r.experiment_id=a.experiment_id AND r.attempt=a.number WHERE a.number>1 AND a.job_id IS NOT NULL AND (r.job_id IS NULL OR a.job_id IS NOT r.job_id)",
            )
            if any(db.execute(q).fetchone() for q in checks):
                raise ValueError("Journal conflict; reconcile before migration")
            if db.execute("PRAGMA main.integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Destination integrity check failed")
        return dest
    except BaseException:
        # Only remove the exclusively-created destination, never the originals.
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(str(dest)+suffix).unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", required=True)
    parser.add_argument("--submissions", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--controllers-stopped", action="store_true", required=True)
    args = parser.parse_args()
    print(migrate(args.experiments,args.submissions,args.destination))


if __name__ == "__main__":
    main()

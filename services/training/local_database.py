"""One local SQLite database. Legacy split journals require offline migration."""
import sqlite3
from contextlib import closing
from pathlib import Path
from training.hpc.experiment_registry import ExperimentRegistry
from .experiment_service import ExperimentStore
from .processing_ledger import ProcessingLedger
from .artifact_catalog import ArtifactCatalog
from .sync_outbox import SyncOutbox


def open_local_database(path):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
            raise RuntimeError("Local SQLite WAL unavailable")
        db.execute("""CREATE TABLE IF NOT EXISTS studio_schema_versions (
            version INTEGER PRIMARY KEY)""")
        db.execute("INSERT OR IGNORE INTO studio_schema_versions VALUES (1)")
    SyncOutbox(path)
    return (ExperimentStore(path), ExperimentRegistry(path),
            ProcessingLedger(path), ArtifactCatalog(path))


def configured_database(cfg):
    """Do not silently abandon existing databases or reset allocation budgets."""
    if "studio_db" not in cfg:
        raise ValueError("Configure studio_db; migrate legacy journals offline first")
    target = Path(cfg["studio_db"]).expanduser().resolve()
    for key in ("experiment_db","submission_db"):
        if key in cfg and Path(cfg[key]).expanduser().resolve() != target:
            raise ValueError("Split journals require explicit offline migration")
    return open_local_database(target)

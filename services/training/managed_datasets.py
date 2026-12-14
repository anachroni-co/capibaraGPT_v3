"""Only handoff-confirmed datasets may be selected in managed mode."""
import re
import sqlite3
from contextlib import closing
from pathlib import PurePosixPath


class ManagedDatasets:
    def __init__(self,catalog,root):
        self.catalog=catalog
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+",root) or ".." in PurePosixPath(root).parts:
            raise ValueError("Invalid trusted dataset root")
        self.root=root.rstrip("/")

    def ids(self):
        with closing(sqlite3.connect(self.catalog.path)) as db:
            rows=db.execute("""SELECT a.sha256 FROM artifacts a JOIN dataset_handoffs h ON a.sha256=h.digest
                WHERE a.owner='gpfs' AND a.locator=h.destination AND h.state IN ('LOCAL_CLEANUP_PENDING','COMPLETED') ORDER BY a.sha256""").fetchall()
        return [r[0] for r in rows if self._valid(r[0])]

    def _valid(self,digest):
        try:
            self.resolve(digest)
            return True
        except ValueError:
            return False

    def resolve(self,digest):
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
            raise ValueError("Managed dataset requires manifest SHA-256")
        expected=f"{self.root}/{digest}/dataset-manifest.json"
        with closing(sqlite3.connect(self.catalog.path)) as db:
            row=db.execute("""SELECT a.owner,a.locator,h.destination,h.state FROM artifacts a
                JOIN dataset_handoffs h ON a.sha256=h.digest WHERE a.sha256=?""",(digest,)).fetchone()
        if not row or row[:3]!=("gpfs",expected,expected) or row[3] not in ("LOCAL_CLEANUP_PENDING","COMPLETED"):
            raise ValueError("Dataset ownership not confirmed for configured GPFS root")
        return str(PurePosixPath(expected).parent)

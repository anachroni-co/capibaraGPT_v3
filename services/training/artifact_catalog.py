"""Canonical artifact references, not payload storage."""
import re
import sqlite3
from contextlib import closing
from pathlib import PurePosixPath
from urllib.parse import urlsplit


class ArtifactCatalog:
    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS artifacts (
                sha256 TEXT PRIMARY KEY, size_bytes INTEGER NOT NULL,
                owner TEXT NOT NULL, locator TEXT NOT NULL,
                UNIQUE(owner, locator))""")

    def register(self, digest, size_bytes, owner, locator):
        """Register trusted, externally verified content. Never transfer bytes."""
        if not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid digest")
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError("Invalid size")
        if not isinstance(locator,str) or not locator or any(ord(c)<32 for c in locator):
            raise ValueError("Invalid locator")
        if owner in ("local","gpfs"):
            if not PurePosixPath(locator).is_absolute() or ".." in PurePosixPath(locator).parts:
                raise ValueError("Absolute trusted path required")
        elif owner == "gcs":
            parsed = urlsplit(locator)
            if parsed.scheme != "gs" or not parsed.netloc or not parsed.path.strip("/") or parsed.query or parsed.fragment or parsed.username or parsed.password:
                raise ValueError("Canonical GCS object URI required")
        else:
            raise ValueError("Unsupported physical owner")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT size_bytes,owner,locator FROM artifacts WHERE sha256=?", (digest,)).fetchone()
            expected = (size_bytes,owner,locator)
            if row:
                if row != expected:
                    raise ValueError("Content already has a canonical owner; reconcile before migration")
                return False
            db.execute("INSERT INTO artifacts VALUES (?,?,?,?)",(digest,*expected))
            return True

    def lookup(self,digest):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT sha256,size_bytes,owner,locator FROM artifacts WHERE sha256=?", (digest,)).fetchone()
        return dict(zip(("sha256","size_bytes","owner","locator"),row)) if row else None

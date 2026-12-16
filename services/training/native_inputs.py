"""Trusted native-file registrations. No browser endpoint accepts filesystem paths."""
import hashlib
import sqlite3
from pathlib import Path
from contextlib import closing
from .cpu_pipeline import inspect_inputs
from .runtime_wheelhouse import build_manifest


class NativeInputs:
    def __init__(self,path):
        self.path=path
        with closing(sqlite3.connect(path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS native_inputs(
                id TEXT PRIMARY KEY,kind TEXT NOT NULL,locator TEXT NOT NULL,
                sha256 TEXT NOT NULL,size_bytes INTEGER NOT NULL)""")

    def register(self,kind,paths):
        if kind == "wheelhouse":
            return self._register_wheelhouse(paths)
        if kind not in ("document","model") or not 1<=len(paths)<=256 or (kind=="model" and len(paths)!=1):
            raise ValueError("Invalid selection")
        rows=[]
        for raw in paths:
            p=Path(raw)
            if not p.is_absolute() or p.suffix.lower()!=(".txt" if kind=="document" else ".model"):
                raise ValueError("Unsupported local file")
            row=inspect_inputs([p])[0]
            if kind=="document":
                with p.open("rb") as f:
                    data=f.read(64*1024*1024+1)
                if hashlib.sha256(data).hexdigest()!=row["sha256"]:
                    raise ValueError("File changed during approval")
                data.decode("utf-8")
            ident=f"native-{kind}-{row['sha256']}"
            rows.append((ident,kind,row["path"],row["sha256"],row["size"]))
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            for row in rows:
                db.execute("INSERT INTO native_inputs VALUES (?,?,?,?,?) ON CONFLICT(id) DO NOTHING",row)
        return [r[0] for r in rows]

    def _register_wheelhouse(self, paths):
        if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
            raise ValueError("Select exactly one wheelhouse directory")
        manifest = build_manifest(paths[0])
        digest = manifest["manifest_sha256"]
        ident = "native-wheelhouse-" + digest
        row = (ident, "wheelhouse", str(Path(paths[0])), digest, manifest["total_bytes"])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO native_inputs VALUES (?,?,?,?,?) ON CONFLICT(id) DO NOTHING", row)
        return [ident]

    def wheelhouses(self, limit=50, offset=0):
        """Read approved identities and size, not local paths or payloads."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id,sha256,size_bytes FROM native_inputs WHERE kind='wheelhouse' ORDER BY id LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [dict(zip(("id", "manifest_sha256", "size_bytes"), row)) for row in rows]

    def approved_wheelhouse(self, ident):
        """Revalidate the selected immutable bundle before any transfer."""
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT locator,sha256,size_bytes FROM native_inputs WHERE id=? AND kind='wheelhouse'", (ident,)).fetchone()
        if not row:
            raise ValueError("Unknown approved wheelhouse")
        manifest = build_manifest(row[0])
        if (manifest["manifest_sha256"], manifest["total_bytes"]) != (row[1], row[2]):
            raise ValueError("Approved wheelhouse changed")
        return Path(row[0]), manifest

    def ids(self,kind):
        with closing(sqlite3.connect(self.path)) as db:
            return [r[0] for r in db.execute("SELECT id FROM native_inputs WHERE kind=? ORDER BY id",(kind,))]

    def resolve(self,kind,ident):
        if kind == "wheelhouse":
            return self.approved_wheelhouse(ident)[0]
        with closing(sqlite3.connect(self.path)) as db:
            row=db.execute("SELECT locator,sha256,size_bytes FROM native_inputs WHERE id=? AND kind=?",(ident,kind)).fetchone()
        if not row:
            raise ValueError("Unknown native input")
        observed=inspect_inputs([row[0]])[0]
        if (observed["sha256"],observed["size"])!=(row[1],row[2]):
            raise ValueError("Approved native input changed")
        return Path(row[0])

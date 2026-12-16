"""Persistent explicit remote permission, shared by local API and workers."""
import sqlite3
from contextlib import closing


class Connectivity:
    def __init__(self,path):
        self.path=path
        with closing(sqlite3.connect(path)) as db,db:
            db.execute("CREATE TABLE IF NOT EXISTS connectivity_policy (id INTEGER PRIMARY KEY CHECK(id=1),remote_enabled INTEGER NOT NULL CHECK(remote_enabled IN (0,1)))")
            db.execute("INSERT OR IGNORE INTO connectivity_policy VALUES (1,0)")

    def enabled(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT remote_enabled FROM connectivity_policy WHERE id=1").fetchone()==(1,)

    def set(self,enabled):
        if type(enabled) is not bool:
            raise ValueError("Explicit Boolean permission required")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("UPDATE connectivity_policy SET remote_enabled=? WHERE id=1",(int(enabled),))
        return self.describe()

    def describe(self):
        return {"remote_enabled":self.enabled(),"reachability":"not_checked","scope":"local_controller","inflight_operations_cancelled":False}

    def require(self):
        if not self.enabled():
            raise RuntimeError("Remote operations disabled by offline policy")


class GuardedTransport:
    def __init__(self,transport,policy):
        self.transport=transport
        self.policy=policy
        self.host_alias=transport.host_alias

    def run(self,*args,**kwargs):
        self.policy.require()
        return self.transport.run(*args,**kwargs)

    def upload_new(self,*args,**kwargs):
        self.policy.require()
        return self.transport.upload_new(*args,**kwargs)

    def upload_file_new(self,*args,**kwargs):
        self.policy.require()
        return self.transport.upload_file_new(*args,**kwargs)

    def upload_verified_file_new(self,*args,**kwargs):
        self.policy.require()
        return self.transport.upload_verified_file_new(*args,**kwargs)

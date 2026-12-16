"""Read-only local queue observations; never infer worker liveness from task state."""
import sqlite3
from contextlib import closing


def worker_status(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN")
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result={}
        for name,table in (("cpu","cpu_tasks"),("dataset","dataset_tasks"),("runtime","runtime_tasks")):
            counts={state:0 for state in ("QUEUED","RUNNING","UNCERTAIN","COMPLETED")}
            blocked=[]
            if table in tables:
                for state,count in db.execute(f"SELECT state,COUNT(*) FROM {table} GROUP BY state"):
                    counts[state]=count
                blocked=[{"id":i,"state":state} for i,state in db.execute(
                    f"SELECT id,state FROM {table} WHERE state IN ('RUNNING','UNCERTAIN') ORDER BY id LIMIT 100")]
            result[name]={"configured_table":table in tables,"counts":counts,"unresolved":blocked}
    return {"queues":result,"dispatch_blocked":any(q["counts"]["RUNNING"] or q["counts"]["UNCERTAIN"] for q in result.values()),
            "process_liveness":"not_observed","scope":"local_sqlite"}

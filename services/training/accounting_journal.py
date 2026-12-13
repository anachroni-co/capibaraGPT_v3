"""Observe final allocation accounting; never refund or change reservations."""
import sqlite3
from contextlib import closing
from training.hpc.remote.slurm_client import normalize
from training.hpc.compute_provider import JobState

TERMINAL={JobState.COMPLETED,JobState.FAILED,JobState.CANCELLED,JobState.TIMEOUT,JobState.PREEMPTED}


class AccountingJournal:
    def __init__(self,path):
        self.path=str(path)
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS final_accounting (
                experiment_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                job_id TEXT NOT NULL UNIQUE, state TEXT NOT NULL,
                elapsed_seconds INTEGER NOT NULL, allocated_gpus INTEGER NOT NULL,
                observed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(experiment_id,attempt))""")

    def record(self,ident,attempt,job,observed,accounting):
        if observed.ref!=job or observed.state not in TERMINAL or observed.exit_code is None:
            raise ValueError("Confirmed terminal accounting required")
        if not accounting or accounting.get("source")!="sacct" or normalize(accounting.get("raw_state",""))!=observed.state:
            raise ValueError("Scheduler observations disagree")
        seconds=accounting.get("elapsed_seconds")
        gpus=accounting.get("allocated_gpus")
        if type(seconds) is not int or seconds<0 or type(gpus) is not int or gpus<0 or (gpus==0 and seconds>0):
            raise ValueError("Incomplete allocation accounting")
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if attempt==1:
                row=db.execute("""SELECT s.job_id,r.gpu_minutes FROM submissions s
                    JOIN reservations r ON r.experiment_id=s.experiment_id
                    WHERE s.experiment_id=? AND s.state='SUBMITTED'""",(ident,)).fetchone()
            else:
                row=db.execute("""SELECT s.job_id,r.gpu_minutes FROM recovery_receipts s
                    JOIN recovery_reservations r ON r.experiment_id=s.experiment_id AND r.attempt=s.attempt
                    WHERE s.experiment_id=? AND s.attempt=?""",(ident,attempt)).fetchone()
            if row is None or row[0]!=job.scheduler_id:
                raise ValueError("No matching reserved job")
            values=(job.scheduler_id,observed.state.value,seconds,gpus)
            prior=db.execute("SELECT job_id,state,elapsed_seconds,allocated_gpus FROM final_accounting WHERE experiment_id=? AND attempt=?",(ident,attempt)).fetchone()
            if prior is not None and prior!=values:
                raise ValueError("Final accounting conflict; manual review required")
            db.execute("""INSERT OR IGNORE INTO final_accounting
                (experiment_id,attempt,job_id,state,elapsed_seconds,allocated_gpus)
                VALUES (?,?,?,?,?,?)""",(ident,attempt,*values))
            return {"attempt":attempt,"job_id":job.scheduler_id,"state":observed.state.value,
                    "reserved_gpu_minutes":row[1],"allocated_gpu_seconds":seconds*gpus,
                    "difference_gpu_seconds":row[1]*60-seconds*gpus,"refund_applied":False}

    def list(self,ident):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("""SELECT attempt,job_id,state,elapsed_seconds,allocated_gpus,observed_at
                FROM final_accounting WHERE experiment_id=? ORDER BY attempt""",(ident,)).fetchall()
        return [dict(zip(("attempt","job_id","state","elapsed_seconds","allocated_gpus","observed_at"),row)) |
                {"allocated_gpu_seconds":row[3]*row[4]} for row in rows]

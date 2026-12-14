"""Atomic local controller journal. Remote I/O never runs in a transaction."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from training.hpc.remote.slurm_client import job_id


class AtomicJournal:
    def __init__(self, store, registry):
        if Path(store.path).resolve() != Path(registry.path).resolve():
            raise ValueError("Atomic journal requires one local database")
        self.path = store.path
        self.registry = registry

    def claim_initial(self, ident, gpu_minutes, budget):
        if type(gpu_minutes) is not int or gpu_minutes < 1 or type(budget) is not int or budget < 1:
            raise ValueError("Positive allocation and budget required")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("UPDATE experiments SET state='SUBMITTING' WHERE id=? AND state='DRAFT'", (ident,)).rowcount != 1:
                raise ValueError("Experiment already claimed")
            db.execute("""INSERT INTO attempts(experiment_id,number,specification,state)
                SELECT id,1,specification,'SUBMITTING' FROM experiments WHERE id=?""", (ident,))
            self.registry.reserve_in_transaction(db, ident, gpu_minutes, budget)

    def confirm_initial(self, ident, scheduler_id):
        job_id(scheduler_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.registry.record_in_transaction(db, ident, scheduler_id)
            if db.execute("UPDATE experiments SET state='SUBMITTED',job_id=? WHERE id=? AND state='SUBMITTING'",
                          (scheduler_id,ident)).rowcount != 1:
                raise ValueError("Missing experiment claim")
            if db.execute("""UPDATE attempts SET state='SUBMITTED',job_id=?
                WHERE experiment_id=? AND number=1 AND state='SUBMITTING'""",
                (scheduler_id,ident)).rowcount != 1:
                raise ValueError("Missing attempt claim")

    def claim_recovery(self, plan, budget):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT number,specification,state,job_id FROM attempts
                WHERE experiment_id=? ORDER BY number DESC LIMIT 1""", (plan.experiment_id,)).fetchone()
            if row is None or row[0] != 1 or row[3] != plan.parent_job_id or row[2] not in (
                    "FAILED","CANCELLED","TIMEOUT","PREEMPTED"):
                raise ValueError("Parent attempt not eligible")
            if not 1 <= plan.checkpoint_step < json.loads(row[1])["max_steps"]:
                raise ValueError("Invalid checkpoint")
            db.execute("""INSERT INTO attempts(experiment_id,number,specification,state,parent_number,checkpoint_step)
                VALUES (?,2,?,'SUBMITTING',1,?)""", (plan.experiment_id,row[1],plan.checkpoint_step))
            self.registry.reserve_recovery_in_transaction(db, plan, budget)

    def confirm_recovery(self, ident, scheduler_id):
        job_id(scheduler_id)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.registry.record_recovery_in_transaction(db, ident, 2, scheduler_id)
            if db.execute("""UPDATE attempts SET state='SUBMITTED',job_id=?
                WHERE experiment_id=? AND number=2 AND state='SUBMITTING'""",
                (scheduler_id,ident)).rowcount != 1:
                raise ValueError("Missing recovery claim")

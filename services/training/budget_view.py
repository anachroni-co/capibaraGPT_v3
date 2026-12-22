"""Read-only budget projection from the existing reservation journal."""
import sqlite3
from contextlib import closing


class BudgetView:
    def __init__(self,registry,profile):
        self.registry=registry
        self.profile=profile

    def snapshot(self,limit=50,offset=0):
        p=self.profile
        with closing(sqlite3.connect(self.registry.path)) as db,db:
            db.execute("BEGIN")
            used=self.registry._used(db)
            evaluation_reserved=self.registry._evaluation_used(db)
            evaluation_pending=self.registry._evaluation_used(db,pending=True)
            observed, gpu_seconds, excess=self.registry._evaluation_observed(db)
            unaccounted_evaluations=self.registry._legacy_evaluation_count(db)
            missing=db.execute("""SELECT COUNT(*) FROM submissions s
                WHERE NOT EXISTS (SELECT 1 FROM reservations r WHERE r.experiment_id=s.experiment_id)""").fetchone()[0]
            rows=db.execute("""SELECT r.experiment_id,1 AS attempt,r.gpu_minutes,s.job_id
                FROM reservations r LEFT JOIN submissions s ON s.experiment_id=r.experiment_id
                UNION ALL
                SELECT r.experiment_id,r.attempt,r.gpu_minutes,s.job_id
                FROM recovery_reservations r LEFT JOIN recovery_receipts s
                ON s.experiment_id=r.experiment_id AND s.attempt=r.attempt
                ORDER BY 1,2 LIMIT ? OFFSET ?""",(limit,offset)).fetchall()
            count=db.execute("SELECT (SELECT COUNT(*) FROM reservations)+(SELECT COUNT(*) FROM recovery_reservations)").fetchone()[0]
            pending=db.execute("""SELECT COALESCE(SUM(r.gpu_minutes),0) FROM reservations r
                LEFT JOIN submissions s ON r.experiment_id=s.experiment_id WHERE s.job_id IS NULL""").fetchone()[0]
            pending+=db.execute("""SELECT COALESCE(SUM(r.gpu_minutes),0) FROM recovery_reservations r
                LEFT JOIN recovery_receipts s ON r.experiment_id=s.experiment_id AND r.attempt=s.attempt
                WHERE s.job_id IS NULL""").fetchone()[0]
        total=p.total_gpu_minutes
        return {"total_gpu_minutes":total,"reserved_gpu_minutes":used,
                "original_reserved_gpu_minutes":used-excess,"charged_gpu_minutes":used,
                "remaining_gpu_minutes":max(0,total-used) if total is not None and not missing and not unaccounted_evaluations else None,
                "over_budget":total is not None and used>total,
                "unconfirmed_gpu_minutes":pending+evaluation_pending,
                "evaluation_reserved_gpu_minutes":evaluation_reserved,
                "evaluation_observed_jobs":observed,
                "evaluation_observed_gpu_seconds":gpu_seconds if observed else None,
                "evaluation_excess_gpu_minutes":excess,
                "evaluation_unconfirmed_gpu_minutes":evaluation_pending,"legacy_unaccounted_jobs":missing,
                "legacy_unaccounted_evaluations":unaccounted_evaluations,
                "actual_consumed_gpu_minutes":None,"scope":"local_cumulative_reservations",
                "max_nodes":p.max_nodes,"max_minutes":p.max_minutes,"devices_per_node":4,
                "count":count,"offset":offset,
                "reservations":[dict(zip(("experiment_id","attempt","gpu_minutes","job_id"),row)) for row in rows]}

    def estimate(self,nodes,minutes):
        if type(nodes) is not int or not 1<=nodes<=self.profile.max_nodes:
            raise ValueError("Invalid nodes")
        if type(minutes) is not int or not 1<=minutes<=self.profile.max_minutes:
            raise ValueError("Invalid duration")
        requested=nodes*4*minutes
        snapshot=self.snapshot(limit=1)
        remaining=snapshot["remaining_gpu_minutes"]
        return {"requested_gpu_minutes":requested,"remaining_gpu_minutes":remaining,
                "fits":remaining is not None and requested<=remaining,
                "advisory_only":True}

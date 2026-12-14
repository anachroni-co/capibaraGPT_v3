"""Read-only deployment profile and bounded remote preflight."""
from dataclasses import asdict


class HPCProfileView:
    def __init__(self,profile,transport,datasets):
        self.profile=profile
        self.transport=transport
        self.datasets=dict(datasets)

    def describe(self):
        return {"provider":"marenostrum5","ssh_alias":self.transport.host_alias,
                "cluster":asdict(self.profile),"dataset_ids":sorted(self.datasets),
                "editable":False,"credentials":"system_openssh"}

    def preflight(self):
        p=self.profile
        # Fixed commands, paths from trusted deployment only. No mkdir/sbatch.
        checks=[
            ("scheduler_tools",["sh","-c","command -v sbatch >/dev/null && command -v squeue >/dev/null && command -v sacct >/dev/null && command -v sinfo >/dev/null"]),
            ("partition_visible",["sinfo","--noheader","--partition",p.partition,"--format=%P"]),
            ("deployment_paths",["sh","-c",'test -d "$1" && test -r "$1/scripts/slurm/train_marenostrum5.sh" && test -x "$2" && test -d "$3" && test -w "$3"',"sh",p.repository,p.python,p.experiment_root]),
        ]
        results=[]
        for name,args in checks:
            try:
                output=self.transport.run(args)
                ok=name!="partition_visible" or p.partition in [line.strip().rstrip("*") for line in output.splitlines()]
                results.append({"check":name,"status":"passed" if ok else "failed"})
            except Exception:
                results.append({"check":name,"status":"unavailable"})
        return {"checks":results,"ready_for_review":all(r["status"]=="passed" for r in results),
                "submission_authorized":False,"account_qos_verified":False,
                "dataset_contents_verified":False}

"""Read-only deployment profile and bounded remote preflight."""
from dataclasses import asdict
import re
import subprocess

_IDENTIFIER=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


def parse_associations(raw,user):
    if len(raw)>262144:
        raise ValueError('Association response too large')
    rows=[]
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields=line.split('|')
        if len(fields)!=5:
            raise ValueError('Unexpected association format')
        cluster,owner,account,partition,qos=fields
        if owner!=user:
            continue
        names=qos.split(',') if qos else []
        if not all(_IDENTIFIER.fullmatch(x) for x in [cluster,account,*names]) or (partition and not _IDENTIFIER.fullmatch(partition)):
            raise ValueError('Unexpected association identifiers')
        row={'cluster':cluster,'account':account,'partition':partition or None,'qos':names}
        if row not in rows:
            rows.append(row)
        if len(rows)>500:
            raise ValueError('Too many associations')
    return rows


_SOFTWARE_FAMILIES = {"cuda", "cudnn", "nccl", "python", "anaconda", "miniforge",
                      "singularity", "apptainer", "jax", "colabfold", "nvidia-hpc-sdk", "openmpi", "ucx",
                      "mkl", "hdf5"}
_MODULE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9][A-Za-z0-9_.+-]*)+")


def parse_software_modules(raw):
    if len(raw) > 262144:
        raise ValueError("Module response too large")
    modules = {}
    for token in raw.split():
        if not _MODULE.fullmatch(token):
            continue
        family = token.split("/", 1)[0].lower()
        if family in _SOFTWARE_FAMILIES:
            modules.setdefault(family, set()).add(token)
    if sum(map(len, modules.values())) > 500:
        raise ValueError("Too many modules")
    return {family: sorted(names) for family, names in sorted(modules.items())}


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

    def software(self):
        """Inventory only: no module load, installation or compute allocation."""
        result = {"status": "unavailable", "modules": {}, "runtime_verified": False,
                  "profile_modified": False, "submission_authorized": False}
        try:
            # Lmod and Environment Modules commonly emit inventory on stderr.
            raw = self.transport.run(["bash", "-lc",
                "LC_ALL=C TERM=dumb module -t avail 2>&1"])
            result["modules"] = parse_software_modules(raw)
            result["status"] = "passed" if result["modules"] else "no_matching_modules"
        except subprocess.TimeoutExpired:
            result["reason"] = "ssh_timeout"
        except subprocess.CalledProcessError:
            result["reason"] = "remote_command_failed"
        except Exception:
            result["reason"] = "inventory_unavailable"
        return result

    def discover(self):
        """Read scheduler association evidence; never infer allocation permission."""
        result={"ssh_alias":self.transport.host_alias,"user":None,"associations":[],
                "visible_partitions":[],"checks":{},"submission_authorized":False,
                "project_scope_verified":False,"allocation_balance_verified":False,
                "profile_modified":False}
        try:
            user=self.transport.run(["id","-un"]).strip()
            if not _IDENTIFIER.fullmatch(user):
                raise ValueError("Invalid remote identity")
            result["user"]=user
            result["checks"]["identity"]="passed"
        except Exception:
            result["checks"]["identity"]="unavailable"
            return result
        try:
            raw=self.transport.run(["sacctmgr","--noheader","--parsable2","show","assoc",
                "where","user="+user,"format=Cluster,User,Account,Partition,QOS"])
            result["associations"]=parse_associations(raw,user)
            result["checks"]["associations"]="passed"
        except Exception:
            result["checks"]["associations"]="unavailable"
        try:
            raw=self.transport.run(["sinfo","--noheader","--format=%P"])
            if len(raw)>262144:
                raise ValueError("Partition response too large")
            names=sorted({line.strip().rstrip("*") for line in raw.splitlines() if line.strip()})
            if len(names)>500 or not all(_IDENTIFIER.fullmatch(x) for x in names):
                raise ValueError("Invalid partition response")
            result["visible_partitions"]=names
            result["checks"]["partitions"]="passed"
        except Exception:
            result["checks"]["partitions"]="unavailable"
        return result

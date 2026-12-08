"""MareNostrum provider for pre-staged code, Python and token datasets."""
from dataclasses import asdict, dataclass
import json
import re
from ..compute_provider import JobRef
from ..accounting import parse_accounting
from ..checkpoint_inventory import parse_inventory
from ..remote.slurm_client import SlurmClient, job_id


@dataclass(frozen=True)
class Allocation:
    nodes: int
    minutes: int


class MareNostrumProvider:
    name = "marenostrum5"

    def __init__(self, profile, transport, registry, experiments):
        self.profile = profile
        self.transport = transport
        self.registry = registry
        self.experiments = experiments  # trusted server-side resolver
        self.slurm = SlurmClient(transport)

    def submit(self, experiment_id):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", experiment_id):
            raise ValueError("Invalid experiment identifier")
        cfg, allocation = self.experiments(experiment_id)
        p = self.profile
        if type(allocation.nodes) is not int or not 1 <= allocation.nodes <= p.max_nodes:
            raise ValueError("Node limit exceeded")
        if type(allocation.minutes) is not int or not 1 <= allocation.minutes <= p.max_minutes:
            raise ValueError("Walltime limit exceeded")
        if cfg.platform != "gpu" or cfg.devices_per_node != 4:
            raise ValueError("MareNostrum ACC profile requires four GPUs per node")
        root = f"{p.experiment_root}/{experiment_id}"
        # The checkpoint location is controlled by deployment, not by the browser.
        if cfg.checkpoint_dir != f"{root}/checkpoints":
            raise ValueError("Checkpoint directory must match experiment root")
        self.registry.reserve(experiment_id, allocation.nodes * 4 * allocation.minutes, p.total_gpu_minutes)
        # Any failure leaves SUBMITTING for explicit reconciliation; no automatic retry.
        self.transport.run(["mkdir", "-m", "700", "--", root])
        self.transport.upload_new(f"{root}/experiment.json", json.dumps(asdict(cfg)))
        exports = (f"NONE,CAPIBARA_REPO={p.repository},CAPIBARA_CONFIG={root}/experiment.json,"
                   f"CAPIBARA_PYTHON={p.python},CAPIBARA_RESUME=0")
        # Use explicit env assignments in the submitting shell; no inherited secrets.
        args = ["--job-name", f"capibara-{experiment_id}", "--account", p.account,
                "--partition", p.partition, "--qos", p.qos, "--nodes", str(allocation.nodes),
                "--ntasks-per-node", "1", "--gpus-per-node", "4", "--cpus-per-task",
                str(p.cpus_per_node), "--mem", f"{p.memory_gb}G", "--time",
                str(allocation.minutes), "--output", f"{root}/%j.out",
                "--error", f"{root}/%j.err", "--export",
                exports.replace("NONE,", "", 1),
                f"{p.repository}/scripts/slurm/train_marenostrum5.sh"]
        ident = self.slurm.submit(args)
        self.registry.record(experiment_id, ident)
        return JobRef(self.name, ident)

    def _check(self, ref):
        if ref.provider != self.name or not self.registry.owns(job_id(ref.scheduler_id)):
            raise ValueError("Job is not registered with this provider")

    def status(self, ref):
        self._check(ref)
        return self.slurm.status(ref)

    def cancel(self, ref):
        self._check(ref)
        self.slurm.cancel(ref.scheduler_id)

    def logs(self, ref, stream="out"):
        self._check(ref)
        if stream not in {"out", "err"}:
            raise ValueError("Unknown log stream")
        experiment = self.registry.experiment_for_job(ref.scheduler_id)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", experiment):
            raise ValueError("Invalid registered experiment")
        path = f"{self.profile.experiment_root}/{experiment}/{ref.scheduler_id}.{stream}"
        # Bound remote output and discard the potentially partial first record.
        # Missing file is normal before the job begins; other failures propagate.
        return self.transport.run(["sh", "-c",
            'if [ ! -e "$1" ]; then exit 0; fi; test -f "$1" && test ! -L "$1" || exit 1; tail -c 262144 -- "$1"',
            "sh", path])

    def health(self):
        self.transport.run(["sh", "-c", "command -v sbatch >/dev/null && command -v squeue >/dev/null && command -v sacct >/dev/null"])
        return {"ssh": "reachable", "slurm_tools": "available"}

    def checkpoints(self, ref):
        self._check(ref)
        ident = self.registry.experiment_for_job(ref.scheduler_id)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", ident):
            raise ValueError("Invalid registered experiment")
        root = f"{self.profile.experiment_root}/{ident}/checkpoints"
        result = self.transport.run(["sh", "-c",
            'if [ ! -e "$1" ]; then exit 0; fi; test -d "$1" && test ! -L "$1" || exit 1; find "$1" -mindepth 2 -maxdepth 2 -type f -name training_metadata.json -printf "%P\\n" | LC_ALL=C sort -r | head -n 100',
            "sh", root])
        return parse_inventory(result)

    def accounting(self, ref):
        self._check(ref)
        ident = job_id(ref.scheduler_id)
        result = self.transport.run(["sacct", "-X", "-j", ident, "--noheader",
            "--parsable2", "--format=JobIDRaw,ElapsedRaw,AllocTRES,State"])
        return parse_accounting(result, ident)

    def reconcile_confirmed(self, experiment_id):
        """Recover only a previously persisted scheduler acknowledgement."""
        ident = self.registry.confirmed_job(experiment_id)
        if ident is None:
            return None
        return JobRef(self.name, ident)

    def history(self, experiment_id):
        return self.registry.history(experiment_id)

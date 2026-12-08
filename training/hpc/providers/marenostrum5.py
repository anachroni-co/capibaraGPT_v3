"""MareNostrum provider for pre-staged code, Python and token datasets."""
from dataclasses import asdict, dataclass
import json
import re
from ..compute_provider import JobRef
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
        self.registry.reserve(experiment_id)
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

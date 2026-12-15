"""MareNostrum provider for pre-staged code, Python and token datasets."""
from dataclasses import asdict, dataclass
import json
import re
from ..compute_provider import JobRef
from ..accounting import parse_accounting
from ..checkpoint_inventory import parse_inventory
from ..recovery_plan import build_recovery_plan
from ..remote.slurm_client import SlurmClient, job_id


@dataclass(frozen=True)
class Allocation:
    nodes: int
    minutes: int


class MareNostrumProvider:
    name = "marenostrum5"

    def __init__(self, profile, transport, registry, experiments, atomic_journal=None):
        self.profile = profile
        self.transport = transport
        self.registry = registry
        self.experiments = experiments  # trusted server-side resolver
        self.slurm = SlurmClient(transport)
        self.atomic_journal = atomic_journal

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
        if cfg.restore_checkpoint is not None or cfg.checkpoint_dir != f"{root}/checkpoints":
            raise ValueError("Checkpoint directory must match experiment root")
        if self.atomic_journal is not None:
            self.atomic_journal.claim_initial(experiment_id, allocation.nodes * 4 * allocation.minutes, p.total_gpu_minutes)
        else:
            self.registry.reserve(experiment_id, allocation.nodes * 4 * allocation.minutes, p.total_gpu_minutes)
        # Any failure leaves SUBMITTING for explicit reconciliation; no automatic retry.
        ident = self._stage_and_submit(experiment_id, root, cfg, allocation)
        if self.atomic_journal is not None:
            self.atomic_journal.confirm_initial(experiment_id, ident)
        else:
            self.registry.record(experiment_id, ident)
        return JobRef(self.name, ident)

    def _stage_and_submit(self, label, root, cfg, allocation):
        p = self.profile
        self.transport.run(["mkdir", "-m", "700", "--", root])
        self.transport.upload_new(f"{root}/experiment.json", json.dumps(asdict(cfg)))
        exports = (f"NONE,CAPIBARA_REPO={p.repository},CAPIBARA_CONFIG={root}/experiment.json,"
                   f"CAPIBARA_PYTHON={p.python},CAPIBARA_RESUME=0")
        # Use explicit env assignments in the submitting shell; no inherited secrets.
        args = ["--job-name", f"capibara-{label}", "--no-requeue", "--account", p.account,
                "--partition", p.partition, "--qos", p.qos, "--nodes", str(allocation.nodes),
                "--ntasks-per-node", "1", "--gpus-per-node", "4", "--cpus-per-task",
                str(p.cpus_per_node), "--mem", f"{p.memory_gb}G", "--time",
                str(allocation.minutes), "--output", f"{root}/%j.out",
                "--error", f"{root}/%j.err", "--export",
                exports.replace("NONE,", "", 1),
                f"{p.repository}/scripts/slurm/train_marenostrum5.sh"]
        if p.reservation is not None:
            args[0:0] = ["--reservation", p.reservation]
        return self.slurm.submit(args)

    def submit_recovery(self, experiment_id, checkpoint_step):
        """Internal dispatch primitive for attempt 2. Not exposed by the API.
        Requires a trusted single controller; never retry uncertain submission.
        """
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", experiment_id):
            raise ValueError("Invalid experiment identifier")
        parent = self.registry.confirmed_job(experiment_id)
        if parent is None:
            raise ValueError("No confirmed parent job")
        ref = JobRef(self.name, parent)
        cfg, allocation = self.experiments(experiment_id)
        observed = self.slurm.recovery_parent(ref)
        plan = build_recovery_plan(self.profile, experiment_id, cfg, allocation,
            attempt=2, parent_attempt=1, parent_status=observed, checkpoint_step=checkpoint_step)
        # Existence only: the native runner performs full metadata and Orbax
        # validation before any optimizer step. Do not claim restore verification.
        source = plan.configuration.restore_checkpoint
        marker = self.transport.run(["sh", "-c",
            'test -d "$1" && test ! -L "$1" && test -f "$1/training_metadata.json" && test ! -L "$1/training_metadata.json" && printf ready',
            "sh", source])
        if marker != "ready":
            raise ValueError("Pinned checkpoint unavailable")
        if self.atomic_journal is not None:
            self.atomic_journal.claim_recovery(plan, self.profile.total_gpu_minutes)
        else:
            self.registry.reserve_recovery(plan, self.profile.total_gpu_minutes)
        # Recheck just before staging; reservations are retained on uncertainty.
        self.slurm.recovery_parent(ref)
        root = f"{self.profile.experiment_root}/{experiment_id}/attempt-000002"
        ident = self._stage_and_submit(f"{experiment_id}-a2", root, plan.configuration, allocation)
        if self.atomic_journal is not None:
            self.atomic_journal.confirm_recovery(experiment_id, ident)
        else:
            self.registry.record_recovery(experiment_id, 2, ident)
        return JobRef(self.name, ident)

    def reconcile_recovery(self, experiment_id, attempt):
        ident = self.registry.confirmed_recovery(experiment_id, attempt)
        return JobRef(self.name, ident) if ident else None

    def _job_root(self, ref):
        experiment = self.registry.experiment_for_job(ref.scheduler_id)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", experiment):
            raise ValueError("Invalid registered experiment")
        attempt = self.registry.attempt_for_job(ref.scheduler_id)
        root = f"{self.profile.experiment_root}/{experiment}"
        return root if attempt == 1 else f"{root}/attempt-{attempt:06d}"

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
        path = f"{self._job_root(ref)}/{ref.scheduler_id}.{stream}"
        # Bound remote output and discard the potentially partial first record.
        # Missing file is normal before the job begins; other failures propagate.
        return self.transport.run(["sh", "-c",
            'if [ ! -e "$1" ]; then exit 0; fi; test -f "$1" && test ! -L "$1" || exit 1; tail -c 262144 -- "$1"',
            "sh", path])

    def runtime_provenance(self, ref):
        self._check(ref)
        path = f"{self._job_root(ref)}/{ref.scheduler_id}.out"
        # Bounded initial log window, not a tail that loses startup evidence.
        return self.transport.run(["sh","-c",
            'if [ ! -e "$1" ]; then exit 0; fi; test -f "$1" && test ! -L "$1" || exit 1; head -c 262144 -- "$1"',
            "sh",path])

    def health(self):
        self.transport.run(["sh", "-c", "command -v sbatch >/dev/null && command -v squeue >/dev/null && command -v sacct >/dev/null"])
        return {"ssh": "reachable", "slurm_tools": "available"}

    def checkpoints(self, ref):
        self._check(ref)
        ident = self.registry.experiment_for_job(ref.scheduler_id)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", ident):
            raise ValueError("Invalid registered experiment")
        root = f"{self._job_root(ref)}/checkpoints"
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

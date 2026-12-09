"""Remote SLURM operations. Never classify an absent job as completed."""
import re
import subprocess
from ..compute_provider import JobRef, JobState, JobStatus


def job_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError("Invalid numeric SLURM job ID")
    return value


def normalize(raw):
    state = raw.strip().split()[0].rstrip("+") if raw.strip() else "UNKNOWN"
    aliases = {"CONFIGURING": "PENDING", "COMPLETING": "RUNNING",
               "NODE_FAIL": "FAILED", "OUT_OF_MEMORY": "FAILED", "BOOT_FAIL": "FAILED",
               "DEADLINE": "TIMEOUT"}
    try:
        return JobState(aliases.get(state, state))
    except ValueError:
        return JobState.UNKNOWN


class SlurmClient:
    def __init__(self, transport):
        self.transport = transport

    def submit(self, args):
        result = self.transport.run(["sbatch", "--parsable", *args]).strip()
        match = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?", result)
        if not match:
            raise RuntimeError("Unrecognized sbatch response; reconcile before retry")
        return match.group(1)

    def status(self, ref):
        ident = job_id(ref.scheduler_id)
        try:
            queue = self.transport.run(["squeue", "--jobs", ident, "--noheader",
                                        "--format=%i|%T"])
        except subprocess.CalledProcessError:
            # Completed jobs can disappear from squeue with a nonzero exit.
            queue = ""
        for line in queue.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 2 and parts[0] == ident:
                return JobStatus(ref, normalize(parts[1]), parts[1])
        accounting = self.transport.run(["sacct", "-X", "-j", ident, "--noheader",
                                         "--parsable2", "--format=JobIDRaw,State,ExitCode"])
        for line in accounting.splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 3 and parts[0] == ident:
                state = normalize(parts[1])
                if state == JobState.COMPLETED and parts[2] != "0:0":
                    state = JobState.FAILED
                return JobStatus(ref, state, parts[1], parts[2])
        return JobStatus(ref, JobState.UNKNOWN, "UNKNOWN")

    def recovery_parent(self, ref):
        """Require current controller evidence, not cached accounting alone.
        Fail closed if the controller has purged the job.
        """
        ident = job_id(ref.scheduler_id)
        result = self.transport.run(["scontrol", "show", "job", "-o", ident]).strip()
        rows = result.splitlines()
        if len(rows) != 1:
            raise ValueError("Ambiguous parent job")
        fields = {}
        for match in re.finditer(r"(?:^|\\s)(JobId|JobState|Requeue)=([^\\s]+)", rows[0]):
            if match.group(1) in fields:
                raise ValueError("Ambiguous controller fields")
            fields[match.group(1)] = match.group(2)
        raw = fields.get("JobState", "")
        state = normalize(raw)
        if fields.get("JobId") != ident or fields.get("Requeue") != "0" or state not in {
                JobState.FAILED, JobState.CANCELLED, JobState.TIMEOUT, JobState.PREEMPTED}:
            raise ValueError("Parent must be terminal and non-requeueable")
        observed = self.status(ref)
        if observed.state != state or observed.exit_code is None:
            raise ValueError("Controller and accounting do not agree")
        return observed

    def cancel(self, ident):
        self.transport.run(["scancel", job_id(ident)])

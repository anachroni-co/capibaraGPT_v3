"""Read-only, evaluation-specific SLURM accounting evidence.

The transport is supplied by the trusted controller, never by report content.
No scheduler submission or cancellation is implemented here.
"""
import re

from . import evolution as e


def validate_job_id(value):
    e.require(type(value) is str and re.fullmatch(r"[1-9][0-9]{0,19}", value), "Invalid evaluation job ID")


def job_name(request_digest):
    e.hex_id(request_digest)
    return "capibara-eval-" + request_digest


def _exact_row(transport, scheduler_id, request_digest, columns, fields):
    validate_job_id(scheduler_id)
    expected_name = job_name(request_digest)
    raw = transport.run(["sacct", "-X", "-j", scheduler_id, "--noheader", "--parsable2",
                         "--format=" + columns])
    rows = [line.strip().split("|") for line in raw.splitlines() if line.strip()]
    e.require(len(rows) == 1 and len(rows[0]) == fields, "Missing or ambiguous evaluation accounting")
    e.require(rows[0][0] == scheduler_id, "Scheduler job identity mismatch")
    e.require(rows[0][1] == expected_name, "Scheduler request identity mismatch")
    return rows[0]


def completed_slurm(transport, scheduler_id, request_digest):
    """Legacy completion receipt; unchanged format and success semantics."""
    ident, name, state, exit_code = _exact_row(
        transport, scheduler_id, request_digest, "JobIDRaw,JobName%100,State,ExitCode", 4)
    e.require(state == "COMPLETED" and exit_code == "0:0", "Evaluation job not successfully completed")
    return {"target": "marenostrum5", "job_id": ident, "job_name": name,
            "state": state, "exit_code": exit_code}


def terminal_slurm(transport, scheduler_id, request_digest):
    """One exact allocation row; terminal only, never infer device utilization."""
    from training.hpc.accounting import parse_accounting
    ident, name, state, exit_code, elapsed, tres = _exact_row(
        transport, scheduler_id, request_digest,
        "JobIDRaw,JobName%100,State%40,ExitCode,ElapsedRaw,AllocTRES", 6)
    e.require(state in {"COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                        "PREEMPTED", "CANCELLED", "BOOT_FAIL", "DEADLINE"}
              or re.fullmatch(r"CANCELLED by [0-9]+", state), "Evaluation job not terminal")
    e.require(re.fullmatch(r"[0-9]{1,3}:[0-9]{1,3}", exit_code), "Invalid scheduler exit code")
    # Reject ambiguous aggregate GPU records before reusing the existing accounting parser.
    gpu_fields = [part for part in tres.split(",") if part.startswith("gres/gpu=")]
    e.require(len(gpu_fields) == 1 and re.fullmatch(r"gres/gpu=[0-9]{1,6}", gpu_fields[0])
              and re.fullmatch(r"[0-9]{1,9}", elapsed), "Missing or invalid GPU allocation accounting")
    usage = parse_accounting(f"{ident}|{elapsed}|{tres}|{state}", ident)
    e.require(usage is not None and usage["allocated_gpus"] is not None, "GPU accounting missing")
    return {"target": "marenostrum5", "job_id": ident, "job_name": name,
            "state": state, "exit_code": exit_code, "elapsed_seconds": usage["elapsed_seconds"],
            "allocated_gpus": usage["allocated_gpus"]}


def binding_for(job, scheduler_id, dispatch_digest):
    e.require(job["target"] == "marenostrum5", "Evaluation scheduler unsupported")
    validate_job_id(scheduler_id)
    e.hex_id(dispatch_digest)
    return {"version": 1, "request": e.digest(job), "checkpoint": job["checkpoint"],
            "artifact": job["artifact"], "protocol": job["protocol"], "target": job["target"],
            "job_id": scheduler_id, "reviewed_dispatch": dispatch_digest}


def match_binding(binding, payload):
    job, report = payload["request"], payload["report"]
    expected = binding_for(job, report["job_id"], binding["reviewed_dispatch"])
    e.require(binding == expected, "Evaluation dispatch binding mismatch")


def validate_observation(proof, binding, receipt, payload):
    match_binding(binding, payload)
    e.require(proof["binding"] == e.digest(binding) and proof["receipt"] == receipt and
              proof["report"] == e.digest(payload["report"]), "Scheduler evidence identity mismatch")
    expected = {"target": binding["target"], "job_id": binding["job_id"],
                "job_name": job_name(binding["request"]), "state": "COMPLETED", "exit_code": "0:0"}
    e.require(proof["accounting"] == expected, "Invalid scheduler observation")

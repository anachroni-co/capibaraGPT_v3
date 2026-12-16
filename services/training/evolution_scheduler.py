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


def completed_slurm(transport, scheduler_id, request_digest):
    """Require one exact accounting row; a job name binds the request digest."""
    validate_job_id(scheduler_id)
    expected_name = job_name(request_digest)
    raw = transport.run(["sacct", "-X", "-j", scheduler_id, "--noheader", "--parsable2",
                         "--format=JobIDRaw,JobName%100,State,ExitCode"])
    rows = [line.strip().split("|") for line in raw.splitlines() if line.strip()]
    e.require(len(rows) == 1 and len(rows[0]) == 4, "Missing or ambiguous evaluation accounting")
    ident, name, state, exit_code = rows[0]
    e.require(ident == scheduler_id, "Scheduler job identity mismatch")
    e.require(name == expected_name, "Scheduler request identity mismatch")
    e.require(state == "COMPLETED" and exit_code == "0:0", "Evaluation job not successfully completed")
    return {"target": "marenostrum5", "job_id": ident, "job_name": name,
            "state": state, "exit_code": exit_code}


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

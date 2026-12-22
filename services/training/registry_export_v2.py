"""Build explicit bounded snapshots without copying raw logs or artifacts."""
import hashlib
from .registry_export import export_manifest,canonical_bytes
from .registry_versions import ManifestV2,manifest_data
from .metrics_service import parse_metrics


def export_v2(experiment,attempts,provider,observations):
    base=export_manifest(experiment,attempts,provider)["manifest"]
    base.update(schema_version="2.0",snapshot_scope="bounded_attempt_observations",
                observations=observations)
    data=manifest_data(ManifestV2.model_validate(base))
    return {"manifest":data,"sha256":hashlib.sha256(canonical_bytes(data)).hexdigest()}


def _attempt_observation(job,attempt,runtime=None):
    result={"attempt":attempt,"job_id":job.scheduler_id,"runtime":None,"runtime_sha256":None,
            "metrics":None,"checkpoints":None,"accounting":None}
    if runtime is not None:
        if runtime["job_id"]!=job.scheduler_id or runtime["attempt"]!=attempt:
            raise ValueError("Mismatched stored runtime evidence")
        result.update(runtime=runtime["record"],runtime_sha256=runtime["sha256"])
    return result


def _checkpoint_markers(markers):
    return [{"step":c["step"],"metadata_present":c["metadata_present"],
             "restore_verified":False,"sha256":None} for c in markers]


def checkpoint_observation(job,attempt,markers,runtime=None):
    """Reuse the monitor inventory without collecting logs or accounting."""
    result=_attempt_observation(job,attempt,runtime)
    result["checkpoints"]=_checkpoint_markers(markers)
    return result


def collect_attempt(provider,job,attempt,devices,runtime=None):
    """Remote snapshots are optional independently; missing data is null."""
    result=_attempt_observation(job,attempt,runtime)
    try:
        result["metrics"]=[{k:m[k] for k in ("step","loss","tokens","tokens_per_second")}
                           for m in parse_metrics(provider.logs(job,"out"),devices)]
    except Exception:
        pass
    try:
        result["checkpoints"]=_checkpoint_markers(provider.checkpoints(job))
    except Exception:
        pass
    try:
        a=provider.accounting(job)
        if a is not None:
            result["accounting"]={k:a[k] for k in ("elapsed_seconds","allocated_gpus","allocated_gpu_hours")}
    except Exception:
        pass
    return result

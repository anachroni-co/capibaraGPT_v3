"""SLURM allocation accounting, not device utilization or billing."""
import re


def parse_accounting(text, job_id):
    for line in text.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 4 or parts[0] != job_id:
            continue
        _, elapsed, tres, state = parts[:4]
        if not elapsed.isdigit():
            return None
        values = dict(p.split("=", 1) for p in tres.split(",") if "=" in p)
        gpu = values.get("gres/gpu")
        count = int(gpu) if gpu is not None and gpu.isdigit() else None
        seconds = int(elapsed)
        return {"elapsed_seconds": seconds, "allocated_gpus": count,
                "allocated_gpu_hours": seconds * count / 3600 if count is not None else None,
                "raw_state": state, "source": "sacct"}
    return None

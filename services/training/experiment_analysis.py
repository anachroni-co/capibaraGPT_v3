"""Conservative, descriptive diagnostics on recent training metrics."""
from statistics import median


def summarize(points):
    if not points:
        return {"latest": None, "observed_points": 0, "flags": []}
    latest = points[-1]
    flags = []
    if len(points) >= 20:
        previous = points[-20:-5]
        recent = points[-5:]
        baseline_loss = median(p["loss"] for p in previous)
        recent_loss = median(p["loss"] for p in recent)
        baseline_rate = median(p["tokens_per_second"] for p in previous)
        recent_rate = median(p["tokens_per_second"] for p in recent)
        if recent_loss > max(baseline_loss * 1.5, baseline_loss + 0.5):
            flags.append("loss_increase")
        if recent_rate < baseline_rate * 0.5:
            flags.append("throughput_drop")
    return {"latest": latest, "observed_points": len(points),
            "first_step": points[0]["step"], "last_step": latest["step"],
            "flags": flags, "snapshot": True}

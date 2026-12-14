"""Parse bounded training log snapshots, never fabricate missing metrics."""
import json
import math


def parse_metrics(text, devices):
    if type(devices) is not int or devices < 1:
        raise ValueError("Invalid device count")
    rows = {}
    for line in text.splitlines():
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                continue
            step, loss, tokens, rate = (item[k] for k in ("step", "loss", "tokens", "tokens_per_second"))
            if type(step) is not int or step < 1 or type(tokens) is not int or tokens < 1:
                continue
            if type(loss) not in (int, float) or type(rate) not in (int, float):
                continue
            if not math.isfinite(loss) or loss < 0 or not math.isfinite(rate) or rate <= 0:
                continue
            rows[step] = {"step": step, "loss": loss, "tokens": tokens,
                          "tokens_per_second": rate, "tokens_per_second_per_gpu": rate / devices,
                          "perplexity": math.exp(loss) if loss < 700 else None}
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
    return [rows[k] for k in sorted(rows)][-500:]

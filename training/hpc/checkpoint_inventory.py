"""Bounded checkpoint inventory; metadata marker is not a restore verification."""
import re


def parse_inventory(text):
    steps = set()
    for line in text.splitlines():
        match = re.fullmatch(r"step-([0-9]{1,12})/training_metadata.json", line.strip())
        if match:
            steps.add(int(match.group(1)))
    return [{"step": n, "name": f"step-{n:012d}", "metadata_present": True,
             "restore_verified": False} for n in sorted(steps, reverse=True)[:100]]

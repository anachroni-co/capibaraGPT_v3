"""Mutate the pure Elixir selection state in an isolated file; never alter app code."""
from pathlib import Path
import subprocess
import tempfile
import re

ROOT = Path(__file__).resolve().parents[1] / "apps/training_studio"
STATE = ROOT / "lib/training_studio/evolution_state.ex"
TEST = ROOT / "test/evolution_state_test.exs"
MUTANTS = {
    "page_authorization": ('"promotion_authorized" => false, "submission_authorized" => false} = page)',
                           '"promotion_authorized" => _, "submission_authorized" => false} = page)'),
    "protocol_mix": ("state.protocol != nil and state.protocol != protocol ->", "false ->"),
    "explicit_selection": ("match?(%{\"protocol\" => ^id}, bundle_on_page(state, checkpoint, digest))", "true"),
    "toggle_invalidate": ("ranking: nil, error: nil}\n          state.protocol", "ranking: state.ranking, error: nil}\n          state.protocol"),
    "response_scope": ("protocol == state.protocol and selected == state.selected", "protocol == state.protocol"),
    "rank_authorization": ('"submission_authorized" => false, "ranking" => ranking}', '"submission_authorized" => _, "ranking" => ranking}'),
    "poll_cadence": ("if(cycle == 3, do: :checkpoints", "if(cycle == 2, do: :checkpoints"),
}


def run():
    source = STATE.read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "evolution_state.ex"

        def test(code):
            path.write_text(code)
            return subprocess.run(["elixir", "-r", str(path), "-r", str(ROOT / "test/test_helper.exs"), str(TEST)],
                                  cwd=ROOT, capture_output=True, text=True, timeout=60)

        baseline = test(source)
        if baseline.returncode or not re.search(r"10 tests, 0 failures", baseline.stdout):
            raise RuntimeError(baseline.stdout + baseline.stderr)
        for name, (old, new) in MUTANTS.items():
            if source.count(old) != 1:
                raise RuntimeError("Stale mutant: " + name)
            result = test(source.replace(old, new))
            if not result.returncode or not re.search(r"10 tests, [1-9][0-9]* failures?", result.stdout):
                raise RuntimeError("Survived or invalid: " + name + "\n" + result.stdout + result.stderr)
            print("KILLED:", name, flush=True)
        print(f"{len(MUTANTS)}/{len(MUTANTS)} killed")


if __name__ == "__main__":
    run()

# Mutation stabilization on main (phase 63)
The main integration introduced a native vocabulary contract test importing
config.model_config. The previous isolated runner copied only services,
training and tests. The full HPC suite passed, while cpu-uncertain-block
reported an infrastructure error. The runner now includes config in its
disposable copy and reports baseline/anchor failures and timeout/XML errors.
The CPU mutation targets the specific safety test, which verifies that an
unresolved task blocks a second valid queued operation before either
processing function runs. The full CPU test file (including the vocabulary
contract) is also explicitly executed as a baseline in the workflow.
Use python scripts/mutation_safety.py --mutant cpu-uncertain-block to isolate
the regression. Running without arguments still requires every curated
mutant to be killed. No runtime security conditions were changed.
CI results pending at commit. No real HPC resources were used.

# Research Dashboard
Compare 2-4 experiments using their latest confirmed attempt, coordinated
stdout reads and stored runtime evidence. No new database or log copies.
Individual loss curves use independent scales; no overlay yet. The API
reports eligibility for a future overlay only with matching observed
dataset/tokenizer digests, context and overlapping steps. Current runtime
usually lacks tokenizer evidence, so eligibility is false. Matching these
fields is not proof of scientific equivalence; objectives, token exposure
and model configuration also matter. GPU-hours per million tokens is an
estimate from median observed throughput and requested GPU count, not
actual utilization or BSC charges. Missing observations remain unavailable.

# Safety mutation tests
Run python scripts/mutation_safety.py on a clean development checkout with
pytest, numpy and requirements-training-api.txt installed.
Eight curated mutations target budget limits, processing deduplication,
manifest integrity, private publication, remote conflict, artifact ownership,
CPU routing and SLURM requeue safety. Each runs in a disposable copy with
a passing baseline. Only pytest test failures count as killed; collection
errors/timeouts do not. CI fails on surviving mutants or infrastructure errors.
No network credentials, accelerator or real scheduler submission required.
This is a targeted regression gate, not a whole-repository mutation score.
Broader automated mutation tooling and Phoenix mutation coverage are future work.

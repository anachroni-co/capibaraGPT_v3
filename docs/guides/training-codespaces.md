# Codespaces client-only development
Select feat/training-studio-hpc and create a Codespace explicitly if desired.
The devcontainer installs CPU development dependencies, starts no services,
forwards no application ports and creates no operational database. Tests
may create temporary isolated SQLite files. No datasets or credentials from
the laptop are copied. The production API factory and automatic dispatcher
reject Codespaces mode; this is a guardrail, not a sandbox against someone
editing code or running other manual CLI tools.
Use a repository-scoped read-only token stored as a Codespaces secret
CAPIBARA_REGISTRY_READ_TOKEN. It must only have Contents read permission on
the designated private scientific registry. Run:
    python -m services.training.registry_reader EXPERIMENT_ID SNAPSHOT_SHA256
The reader uses GET only, verifies privacy, pins main to a commit and verifies
canonical manifest bytes. It displays the snapshot to stdout, no local cache
or operational authority. Do not copy raw data or checkpoints into Codespaces.
Live access to the authorized laptop controller requires a separately reviewed
private authenticated tunnel; no public forwarding or tunnel is configured.
Codespaces billing/quotas depend on the account and organization; no Codespace
is created automatically. Linux packaging and real HPC smoke tests remain
release gates. macOS/Windows/TPU are deferred.

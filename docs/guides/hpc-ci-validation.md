# CI validation
Commit 31b6572 passed 50 HPC unit tests, 1 numerical JAX/Orbax test,
10 API/analysis/security tests and a two-device single-process CPU collective
smoke. Phoenix compiled and its initial test passed on 39e19a4.
These are CPU and simulated-provider results, not MN5 validation.
Dashboard tests use an in-process HTTP adapter, not real SSH or FastAPI.

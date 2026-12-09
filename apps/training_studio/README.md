# Capibara Training Studio — private Phoenix MVP

Requires Elixir 1.17+, compatible OTP, Hex and access to dependencies.
Run from this directory:

    mix deps.get
    mix compile
    mix test

Set SECRET_KEY_BASE (64+ bytes), STUDIO_PASSWORD and TRAINING_API_TOKEN
(32+ bytes each, random secrets), TRAINING_API_URL (default local API),
and PHX_SERVER=true. Run mix phx.server. Open http://127.0.0.1:4001
with Basic Auth user operator. Bind is loopback-only by design; use a
trusted SSH tunnel or properly authenticated TLS reverse proxy for access.
Do not expose directly on a public interface. Session/operator model is
single-user, not multi-tenant. Never put secrets in frontend assets.

Supports catalog listing, draft creation, explicit submit confirmation,
manual scheduler status and cancel confirmation. API calls are synchronous
and mutations are never automatically retried. Metrics snapshots, graphs, manual inspection and optional polling are available.
Remote resume, pagination controls and async tasks remain pending.
CI has compiled Phoenix and exercised LiveView against a real loopback FastAPI
service with a simulated SLURM provider; no live cluster or browser validation.

Desktop direction: CPU-only laptop, remote GPU/TPU training. See
[architecture ADR](../../docs/guides/training-hybrid-architecture.md).

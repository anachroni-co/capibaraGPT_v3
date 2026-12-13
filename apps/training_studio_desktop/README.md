# Capibara Training Studio Desktop

Tauri v2 development shell. Phoenix LiveView remains the only operational UI.
The native window loads http://127.0.0.1:4001/ and denies navigation to other
origins and new windows. No IPC commands, remote capabilities, shell plugin
or embedded bearer token. Existing Phoenix operator authentication remains
required; native WebView authentication must be verified on each platform.

Start the trusted local FastAPI and Phoenix services first, using their
existing deployment environment variables and a single API worker.
Then from src-tauri run cargo run. This initial shell does not start, stop,
or authenticate the services; it is not an installer. Do not start it when
an untrusted process could own the loopback port. Service identity and
readiness checks, supervised child processes, keychain, native file selection,
and packaging are future phases. No credentials in URL or source.
No GPU dependencies, network compute submission or data migration added.
Linux CI compiles and tests the navigation predicate, not a GUI session.
Cargo dependency resolution is not yet locked for reproducible packaging.


## Opt-in development supervisor

Set CAPIBARA_DESKTOP_SUPERVISED=1 and configure absolute trusted paths:
CAPIBARA_DESKTOP_REPO, CAPIBARA_DESKTOP_PYTHON, CAPIBARA_DESKTOP_MIX and
CAPIBARA_TRAINING_PROFILE. Install dependencies first. Supply existing
CAPIBARA_TRAINING_TOKEN, STUDIO_PASSWORD and SECRET_KEY_BASE via a trusted
local environment. Do not commit credentials. Run cargo run from src-tauri.

The supervisor rejects occupied ports, starts one Uvicorn worker then Phoenix,
waits for TCP listeners, and stops its own direct children on normal exit
or partial startup failure. It never issues scancel. This is a development
prototype, not a production service identity check: TCP readiness is not
authenticated, port checks have a race, output is suppressed, and child
termination is forceful, not graceful or process-tree-wide. Do not use
supervised mode during active local transfers or on an untrusted machine.
The default external-service mode remains unchanged. Workers, single-instance
locking, keychain, authenticated health checks and graceful process-group
shutdown remain future work.

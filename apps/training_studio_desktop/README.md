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


## Readiness and shutdown hardening

Supervised mode holds an advisory lock in the trusted profile directory,
checks authenticated readiness endpoints using a fresh 256-bit launch nonce,
and refuses redirects or HTTP proxies. On Unix it attempts SIGTERM before
force-killing its direct children after five seconds. The lock scopes to
the profile directory; fixed ports remain a secondary guard. The launch
nonce prevents accidental acceptance of a stale service, not a malicious
same-user process that can inspect environment or intercept the port.
Readiness sends credentials over loopback HTTP; a port-binding race remains.
External-service mode is unchanged. No worker supervision or process-tree
termination yet, and no active-transfer-safe shutdown claim. Build generates
a placeholder PNG for development; actual installer branding is pending.


## Opt-in automatic local worker dispatch
Set CAPIBARA_DESKTOP_WORKERS=1 together with supervised mode. The supervisor
starts at most one one-shot dispatcher at a time, polls every three seconds
after exit, and pauses on a nonzero process exit. The dispatcher selects
only explicitly queued operations, prioritizes dataset transfers, and
blocks both queues when either contains RUNNING/UNCERTAIN. Existing
worker locks remain authoritative; no scheduler submissions or retries.
Normal window close/exit is vetoed while the owned dispatcher is alive;
request close again after it completes. Closing pauses further dispatch.
Forced OS termination and externally launched workers are not protected.
The feature remains experimental until desktop CI and native runtime tests
pass. Worker status/error presentation and cross-process SSH limits remain
pending. A BLOCKED dispatcher performs no work, although polling continues.


## Native input selection
Supervised mode adds a Datasets menu with TXT multi-select and SentencePiece
model selection. Native Rust invokes a fixed local Python registration module
with paths via stdin, without browser IPC or arbitrary shell commands.
SQLite stores content-addressed approvals and original locators, not copies.
Refresh CPU options in Phoenix after importing. Changed bytes invalidate the
approval on resolution; reselect to approve the new digest. Model semantics
are checked during tokenization. This is a trusted local development feature:
same-user filesystem races remain possible, registrations are not yet
supervised for shutdown, duplicate digest registrations retain the first
locator, and macOS/Windows dialogs need platform validation.


## Release scope — Linux first
The first desktop release targets Linux only. macOS and Windows installers,
native platform credential integration, packaging and end-to-end platform
validation are deferred to future releases. No macOS or Windows release jobs
will be introduced for this milestone.

## Linux credential management
Supervised mode now requires CAPIBARA_DESKTOP_CREDENTIALS=secret-service
or =environment. API bearer token and Phoenix session signing key are
freshly generated using OS randomness on every launch; the signing key
rotation invalidates previous browser sessions. Only the operator password
persists. For Linux install libsecret-tools and provision a password of
32–256 printable ASCII non-space characters explicitly using the system
keyring tool (enter it through its hidden prompt, never in argv):
    secret-tool store --label="Capibara Training Studio operator" application io.anachroni.trainingstudio credential operator-v1
Use CAPIBARA_DESKTOP_CREDENTIALS=secret-service after provisioning.
Missing/locked keyring fails closed; no automatic overwrite or fallback.
Environment mode explicitly accepts STUDIO_PASSWORD for development.
The supervisor passes generated service credentials only to necessary child
environments; no SQLite, URLs, source files, command arguments or logs.
This does not defend against a malicious same-user process. SSH stays with
system OpenSSH/agent. GitHub Registry token provisioning and publication
worker integration are not implemented here. Linux keyring runtime testing
requires a real desktop session; unit CI does not access a user keyring.

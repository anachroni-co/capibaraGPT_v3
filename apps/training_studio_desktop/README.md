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

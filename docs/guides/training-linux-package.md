# Linux packaging candidate
Initial target Ubuntu 24.04 amd64 (Python 3.12 ABI). Debian and other
distributions require compatibility tests. CI produces a .deb candidate and
checks installation and controller imports; it does not publish a release.
No AppImage yet: its relocatable Python and BEAM runtimes require separate
validation. macOS/Windows remain deferred.
Installed code lives in /opt/capibara-training-studio. The launcher expects
$XDG_CONFIG_HOME/capibara-training-studio/profile.json (default ~/.config).
Set studio_db, corpus_root and local_shard_root explicitly under the desired
persistent data directory (default ~/.local/share/capibara-training-studio).
The launcher creates directories but never rewrites profiles or databases.
Provision Secret Service operator password before launch. The package does
not contain any credentials or data. No automatic migration or GPU runtime.
Dependencies are not yet fully locked; artifacts are unsigned development
candidates. Native desktop session, Phoenix release readiness, upgrades,
rollback, and real HPC smoke tests remain release gates. Stop the application
and workers before replacing installed files.

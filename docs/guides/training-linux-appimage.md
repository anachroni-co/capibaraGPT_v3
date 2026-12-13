# Linux AppImage candidate
The portable candidate reuses the exact verified deb payload, rather than
rebuilding or duplicating the codebase. AppRun resolves its own directory,
uses the same XDG profile and data as the installed variant, and never
copies SQLite or datasets. Do not run both controllers simultaneously.
The first target remains Ubuntu 24.04 amd64 with host Python 3.12,
WebKitGTK, GTK, OpenSSH and Secret Service dependencies. AppImage is not
yet a self-contained universal Linux binary. It does not need root to
launch once host prerequisites are installed. FUSE or extract-and-run
may be needed. Phoenix readiness and native GUI remain release gates.

CI always checks relocated controller imports. To enable actual AppImage
creation, configure repository variables APPIMAGETOOL_URL pointing to an
official versioned GitHub release asset and APPIMAGETOOL_SHA256 to its
independently verified SHA-256. No mutable latest URL or unverified tool.
The build script verifies the tool and deb hashes, packages and tests
--check-runtime on the resulting AppImage, and emits a separate checksum.
Without configured variables CI skips actual AppImage creation. No release
is published automatically. No GPU runtime, credentials, raw data or
checkpoints are packaged. macOS/Windows/Google TPU remain deferred.

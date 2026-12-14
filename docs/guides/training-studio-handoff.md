# Training Studio development handoff — phase 61
Historical stop point: feat/training-studio-hpc at de93dd4. Integrated into main via PR #164 on 2026-12-14. Main is now canonical; old branch retained as historical reference. No release tag.
Baseline 340e0e336a1573b77df0179ae6abc6b16d85682c: HPC 222 tests passed
(run 49176554908), mutation 25/25 (49176554954). Linux deb first build and
install succeeded (49176145406); native Rust build succeeded (49176145249).
Latest package/GUI workflows must be checked before release.
Phase 61 adds real CPU ingestion, SentencePiece, SQLite restart, dispatcher
subprocess and receipt recovery integration through the production API.
It is not a GUI test or an actual HPC smoke test. Historical phase 61 CI passed: 223 Python tests (49176801251), 25/25 curated mutations (49176801034), Phoenix (49176801028). Linux package and relocated AppDir passed at phase 60 (49176554912); actual AppImage build skipped. These results do not certify the newer main integration commit.

## Resume gates (in order)
1. Run all specialized workflows on main, fix failures before features.
2. Install current deb on Ubuntu 24.04 amd64; validate real Tauri window,
   Basic Auth, LiveView websocket, native import, Secret Service, startup,
   shutdown during work, and preservation of user profile/DB across upgrade.
   Review interpreter relocation, locked dependencies and signing.
3. AppImage: configure verified appimagetool URL/digest, build and test
   on target host; host Python 3.12 and GTK dependencies remain.
4. Provision private anachroni-co/capibara-training-registry (last lookup
   returned 404), least privilege credentials, verify a real publication.
   Codespaces stays read-only; no tunnel or instance has been created.
5. On MareNostrum 5 confirm actual allocation, SSH host identity, account,
   partition, QoS, GPFS, modules, runtime and quotas. Explicit operator
   authorization for a small GPU smoke job, then distributed and recovery
   tests. No real GPU jobs have been submitted during this development.
6. Review release readiness and only then decide tag/release 0.1.0.

## Scope constraints
Laptop CPU only. One operational SQLite authority. GPFS for heavy remote
artifacts, GitHub for code and scientific metadata. Never duplicate data
or silently retry ambiguous operations. No automatic GPU dispatch.
macOS and Windows installers, native platform credentials and TPU dispatch
are future releases. Do not start further development phases until requested.

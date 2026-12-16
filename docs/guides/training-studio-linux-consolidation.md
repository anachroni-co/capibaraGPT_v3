# Training Studio — post-workshop Linux consolidation

Status: work in progress. This document is the acceptance checklist for the next candidate, not a release certification. Target: a stable Linux amd64 desktop candidate (Ubuntu 24.04 / WSL2), with no expansion into unrelated features.

## Observed workshop evidence

- Ubuntu/WSL2 installation and Chrome at localhost:4001 worked. Desktop LiveView clicks failed in the tested package; the main branch contains a loopback-origin fix, not yet validated in that installed desktop build.
- SSH login through a manually authenticated OpenSSH control master worked. Non-interactive authentication is not automatically provisioned; host identity must stay verified.
- A Slurm GPU smoke job completed, and a separate single-H100 JAX smoke ran ten steps with loss decreasing from 1.00128794 to 0.99426651 (JAX 0.4.30, CUDA 12.6 module, Python 3.9). This is not a CapibaraGPT training or checkpoint validation.
- A clean source checkout was transferred and the remote commit matched the local one. This was a manual transfer, not Studio transfer validation.
- The module Python 3.11.5-gcc requires MKL and HDF5; the attempted environment was not yet created. ColabFold lacked Flax, Optax and Orbax.
- The workshop reservation expired; an accepted or completed job does not prove future permission or allocation. Do not retain or publish workshop credentials, private paths or account identifiers.

## Implementation and acceptance gates

### 1. Read-only HPC environment discovery
- [x] Include MKL and HDF5 in the existing filtered module inventory.
- [x] Inspect selected modules' literal Lmod Lua prerequisites, dependencies and conflicts through the Infrastructure panel; bounded metadata parsing, validated identifiers, positional SSH arguments and redacted diagnostics. Unsupported formats or declarations require review. No module text is executed locally.
- [x] Preview load order for one to eight explicitly selected module versions, with missing/ambiguous requirements, cycles, conflicts and unsupported declarations blocked. No automatic version choice or module loading. Environment provisioning remains pending and requires operator approval.
- [x] Compare configured Python's installed package metadata against a pinned candidate CUDA 12 stack via an authenticated read-only diagnostic (no JAX imports or GPU initialization).
- [x] Local wheelhouse fingerprint and hash-lock generation for the candidate stack (no transfer/install; dependency closure and GPU compatibility not established). See below.
- [ ] Prepare an actual offline wheelhouse or approved container and validate dependency closure and provenance before installation. Validate installed versions, imports, GPU placement and an optimizer step in an authorized compute job. No install or GPU dispatch on discovery.
- [ ] Expose errors and remote connectivity status through the existing Infrastructure panel without changing a profile implicitly.

### 2. Managed transfers
Reuse the existing managed datasets pipeline and the [transfer roadmap](training-hpc-transfer-roadmap.md).
- [x] Add read-only dedicated transfer-alias identity and configured dataset-root permission diagnostics via the existing guarded OpenSSH transport. No login fallback for diagnostics; require canonical root and report quota unverified.
- [ ] Verify actual endpoint and per-account quota evidence; extend approved roots for other transfer classes.
- [x] Native Runtime menu selects a wheelhouse folder, validates its manifest and records the opaque approved identity in the existing SQLite native input catalog. No browser path registration or file copy; changes require a new selection.
- [ ] Add explicit upload/download for pinned source, datasets, runtime packages and completed checkpoints; use native input selection where supported.
- [x] Runtime upload queue in the existing SQLite dispatcher: explicit operator transfer and quota review, separate trusted destination, byte cap, per-wheel checksum progress, manifest and lock verification, no automatic overwrite or retry. Verification-only recovery after explicit confirmation that the remote process stopped.
- [x] Source staging from native-selected clean Git repository: exact tracked commit, bounded temporary Git archive verified against blob IDs (no symlinks, submodules, export omissions or Git history), separate configured root, same transfer queue and verified receipt. No automatic extraction or execution.
- [ ] Add checkpoint download and cancellation/cleanup policy; an incomplete staging remains blocked until reconciled by an operator.
- [ ] Exercise interruption, quota exhaustion, hash mismatch and offline behavior.

### 3. Slurm lifecycle
- [ ] Verify existing draft/submit, status, cancel, accounting and logs end to end using the same controller and SQLite authority.
- [ ] Distinguish pending, running, completed, failed, unavailable and unknown outcomes; handle expired reservations without silent fallback or duplicate jobs.
- [ ] Verify account/QoS/partition/runtime and budget separately, require explicit submit/cancel approval, and display bounded logs without secrets.
- [ ] With renewed authorized HPC access, run a small one-GPU CapibaraGPT v3 smoke with synthetic data, finite loss, checkpoint and restore evidence. Otherwise mark live validation blocked rather than simulating success.

### 4. Desktop and packaging
- [ ] Resolve the Req dependency security advisories reported by Hex (CVE-2026-49755 and CVE-2026-49756); verify patched versions and pin dependency resolution before release.
- [ ] Validate actual Tauri window and Phoenix LiveView upgrade on both explicit loopback hosts; confirm clicking performs intended actions. Reject unexpected origins and retain authentication.
- [ ] Verify startup/shutdown, Secret Service, Chrome fallback and state persistence across an upgrade; never put tokens in logs or package artifacts.
- [ ] Run Python targeted and full HPC tests, mutation/safety tests, Phoenix integration, desktop build and Linux package CI. Build a fresh deb, verify checksum, install and smoke-test on Ubuntu/WSL2.
- [ ] Do not tag, merge or label production-ready until tests and manual acceptance are reviewed. Keep Windows/macOS packaging and additional feature work out of this PR.

## Exit criteria
Every check has evidence or an explicit blockade. A candidate package is reproducible and usable locally even when HPC is unavailable. Actual HPC submission, training and transfers are never declared validated solely from mocked tests or workshop observations. No secrets in code, fixtures, PR or artifacts.


## Local offline runtime preparation (candidate, operator CLI)

On an authorized Linux amd64 Python 3.11 workstation, download into a **new empty**
directory with the candidate top-level requirements:
```bash
python3.11 -m pip download --only-binary=:all: -r requirements-training-hpc-cuda12.txt -d "$HOME/capibara-wheelhouse"
python3.11 -m services.training.runtime_wheelhouse "$HOME/capibara-wheelhouse" --format bundle > "$HOME/capibara-wheelhouse-bundle.json"
```
Keep outputs outside the wheelhouse. The bundle contains the manifest and lock
from the same scan. Revalidate the manifest before transfer and use the exact hash lock.
The utility refuses links, duplicate distributions, mismatched wheel metadata,
non-wheel files and missing candidate versions; it does not authenticate publishers
or verify target ABI, full dependency closure, CUDA compatibility or actual installation.
Do not install from an unverified source. No remote installation or transfer is
performed by this utility. Transfer receipts, approved remote
environment creation and actual smoke remain separate gates.


## Runtime staging profile (disabled unless explicitly configured)

A trusted deployment profile may add `runtime_transfer_root` (an existing
canonical absolute directory separate from the dataset root),
`runtime_transfer_max_bytes` (administrator-approved per-bundle byte cap),
and a dedicated `transfer_ssh_alias` distinct from the login alias.
The operator must review real project quota and explicitly approve each upload.
The byte cap is not quota evidence. The UI lists the target and approved size;
the same existing local dispatcher handles the queued runtime transfer when
connectivity is enabled. Files are staged in a new digest directory, per-file
SHA-256 and exact inventory are verified, and the final receipt does not authorize
installation. If interrupted, the task blocks dispatch and "verify destination
without resending" can recover a lost acknowledgement only after the previous
remote process is confirmed stopped. Partial/conflicting files remain blocked;
there is no automatic deletion, overwrite or retry. No actual MN5 upload has
been performed during this implementation.


## Source staging profile

To enable code staging, configure `source_transfer_root` (an existing
canonical absolute directory distinct from runtime and dataset roots) and
`source_transfer_max_bytes` (approved byte cap), with the dedicated transfer
alias. The native Runtime y código menu can register a clean Git checkout
when local Git is installed. Ignore untracked files; all tracked files are
included, so the operator must review them for secrets before approving.
The temporary archive is deleted locally after registration and recreated
at dispatch; the exact revision and archive SHA are revalidated. Git
export-ignore/export-subst changes, symlinks and submodules fail closed.
The remote verified receipt contains the commit and manifest digest, not a
claim that the source is installed, extracted, or ready to train. Existing
runtime and dataset paths are unchanged. No source upload has yet been made
against a live HPC endpoint during this implementation.

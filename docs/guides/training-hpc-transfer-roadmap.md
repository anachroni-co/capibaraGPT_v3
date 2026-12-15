# Training Studio: managed HPC transfers

Status: proposed extension, not implemented. Existing managed dataset transfer remains the canonical data pipeline.

## Operator interface
Add an Infrastructure / Transfers panel with separate login and transfer SSH aliases, explicit connectivity authorization, verified host keys, remote directory browsing restricted to approved roots, native local file selection, upload/download direction, queue, progress, byte counts, checksums and transfer receipts.

## Transfer classes
- Source: clean Git checkout pinned to commit, preserve provenance, stage in approved code root.
- Datasets: reuse existing dataset lifecycle and canonical ownership; never create a second competing pipeline.
- Runtime: offline wheels or approved Singularity images, pinned digest and platform.
- Models and checkpoints: download verified completed artifacts, preserve manifest and lineage.
- Logs: bounded read-only retrieval.

## Safety and implementation gates
Use the dedicated transfer alias and system OpenSSH credentials; never trust ssh-keyscan alone or disable strict host checking. Check quota and destination permissions before writes; never infer shared quota as a personal allocation. Require explicit operator approval per transfer; no shell fragments from user inputs, path traversal, symlink escapes, silent overwrites, automatic deletions or implicit submission. Use staging and checksum verification before publication. Interrupted transfers must reconcile before retry, with resumability only when verified by the selected transport. Downloads must not expose arbitrary remote paths. No automatic transfer or training when offline.

## Phases
1. Read-only transfer endpoint diagnostics, approved roots, quota evidence.
2. Explicit pinned source upload with verified receipt and existing queue integration.
3. Runtime and checkpoint transfer classes, native picker and progress UI.
4. Integration tests, fault injection, safety mutations, actual BSC transfer validation and package release.

Workshop evidence: transfer1.bsc.es host key not yet trusted locally; do not bypass verification. Login connectivity alone does not establish transfer connectivity.

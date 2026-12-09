# Private scientific registry publication
Create anachroni-co/capibara-training-registry as PRIVATE, initialize main
with a README, and grant the desktop a narrowly scoped Contents read/write
credential for this repository only. Never commit credentials.
The publisher verifies repository identity and privacy; operators must
restrict visibility changes. Snapshots are create-only at
experiments/<id>/snapshots/<sha256>.json. Exact bytes are read back at a
pinned branch commit. Conflicts are never overwritten. The receipt is the
verified containing commit, not necessarily the introducing commit.
Lost responses leave PUBLISHING; reconcile reads only. Absent remote content
remains blocked. Local payload can be discarded explicitly after publication,
retaining receipt. Tests use mock HTTP; no repository creation, real publication,
API/UI wiring or background worker is provided.

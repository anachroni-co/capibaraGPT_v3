# Dataset lifecycle operator view and runtime evidence 1.1
Read-only paginated lifecycle inventory is exposed only through authenticated
API and Phoenix. Transfer and ownership actions are deliberately not exposed
yet: long-running transfers require a durable worker and explicit controls.
Runtime evidence 1.1 records the pinned dataset manifest identity and declared
tokenizer digest. Ingestion and scientific manifest validation bind the
observed digest to the requested dataset ID. Legacy evidence 1.0 retains
its original canonical representation. The observation is not an attestation.
No real HPC execution or deletion.

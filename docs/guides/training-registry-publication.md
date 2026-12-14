# Scientific registry publication (Linux)
Provision the separate private anachroni-co/capibara-training-registry
repository with main and a fine-grained token limited to its contents.
The repository was not accessible to the development connector; no live
publication has been performed. Store the token through Secret Service:
    secret-tool store --label="Capibara scientific registry" application io.anachroni.trainingstudio credential github-registry-v1
Enable github_registry_enabled in the trusted profile. Review and queue a
scientific snapshot, authorize connectivity, select its digest, and explicitly
confirm publication in Phoenix. The API reads the keyring only on demand.
No automatic publisher or retry. A PUBLISHING item is reconciled by reading
matching remote bytes, never by creating them again. Offline blocks each HTTP
request. The existing worker lock serializes publication with CPU/GPFS tasks.
HTTP calls may exceed the UI timeout; inspect the queue before another action.
Local payload retention remains explicit. No large files or raw data are sent.
The remote privacy check is not atomic with the write; administrators must
maintain repository privacy. Linux only; macOS/Windows/TPU deferred.

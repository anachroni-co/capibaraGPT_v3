# MareNostrum remote provider

Configure an administrator-owned OpenSSH host alias with verified known_hosts,
authentication permitted by BSC and an approved login/transfer endpoint. No
password, private key or host is embedded. BatchMode fails rather than bypassing
interactive authentication; confirm whether site access supports this workflow.

Stage code, Python/CUDA environment and immutable token shards separately.
The provider transfers only experiment JSON and submits the pre-staged SLURM
script using explicit account/partition/QoS/resource limits. The experiment root
must already exist. The profile and experiment resolver are trusted server-side
configuration, not browser input. Dataset paths require an authorized catalog
before exposing an API. SQLite must reside on durable local storage; use one
registry per cluster/account. A failed or ambiguous submission is not retried:
an operator must reconcile it with SLURM using the unique job name before
creating another experiment. Cancel/status are restricted to registered IDs.

No real connection, data transfer, allocation, or site-specific validation has
been performed. Bulk transfer, automatic reconciliation, resume submission,
log streaming, API authentication and UI remain separate work.

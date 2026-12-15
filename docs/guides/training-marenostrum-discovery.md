# MareNostrum connection discovery — phase 63
Use an administrator-configured OpenSSH alias (for example mn5) with HostName
glogin1.bsc.es and your own BSC User. Verify the server host key using BSC
instructions, then authenticate interactively in a terminal before using the
noninteractive BatchMode transport. No passwords or private keys in the API.
The existing trusted deployment profile is still required; this is not yet a
first-launch profile generator. Authorize connectivity and click Discover
SLURM associations. Fixed commands id -un, sacctmgr show assoc filtered by
remote identity, and sinfo list visible partitions. No sbatch, no write or
profile mutation. Association records are filtered to the authenticated user;
empty partition is unspecified, not universal access. QoS and partition
visibility do not establish eligibility, project scope, expiry or quota.
The local budget is not the official BSC balance. Ask the allocation owner
or BSC for current entitlement and approved scientific scope. Partial or
unavailable results are explicit. Output bounds apply after SSH capture;
three sequential calls may exceed the UI timeout. Real BSC validation remains
pending. Next: standalone first-launch discovery before a complete profile,
guided explicit selection and local profile validation; no automatic jobs.

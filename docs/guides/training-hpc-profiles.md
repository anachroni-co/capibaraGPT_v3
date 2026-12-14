# HPC profile and connection diagnostics
Operator UI displays the configured profile read-only and runs a bounded
diagnostic asynchronously. Commands check scheduler tools, exact partition
visibility and accessibility of staged code, interpreter and output root.
No jobs or files are created. No browser-provided SSH destinations or shell
commands. Credentials remain with system OpenSSH and known_hosts.
Passing checks is not account/QoS authorization, dataset verification or a
real allocation test. Three sequential SSH calls may exceed the UI timeout;
no remote cancellation is promised. Profile editing and allocation identity
migration remain deferred to avoid invalidating existing reservation journals.

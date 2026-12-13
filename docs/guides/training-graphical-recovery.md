# Graphical dataset recovery
Phoenix may recover a committed receipt offline under the existing worker lock,
or explicitly authorize an interrupted stage resume while online. The latter
requires operator confirmation that previous remote work stopped. Authorization
is persisted and consumed before remote work; failure requires fresh approval.
The dispatcher processes this exceptional recovery before ordinary queues.
It does not retry failed transfers automatically. CPU recovery remains manual.
The desktop supervisor pauses on worker failure: restart it after reconciliation
or use the explicit worker CLI. No remote process liveness is inferred.

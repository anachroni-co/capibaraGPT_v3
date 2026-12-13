# HPC Studio scientific workflow
TPU work is deferred; the preflight remains disabled. The Phoenix operator
can collect per-attempt provenance, read local evidence, preview manifest v2
and explicitly enqueue that exact reviewed snapshot. No GitHub publication
or compute submission is triggered. Server keeps at most 16 recent previews
in memory, indexed by experiment and digest; eviction/restart requires a
fresh review. A browser cannot substitute arbitrary scientific evidence.
The existing direct queue endpoint remains for API clients. Remote snapshot
collection is synchronous and may exceed the UI timeout; async monitoring
and desktop packaging remain pending. The HTTP integration fixture uses the
MN5 provider identifier with a simulated implementation, never real SSH.

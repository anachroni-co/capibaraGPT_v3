# LiveView / FastAPI HTTP integration
CI starts a loopback-only Uvicorn fixture using the production API factory
and a temporary SQLite experiment store. A simulated provider records job
states in memory. No SSH, credentials for a real cluster, or real allocations.
LiveViewTest runs the authenticated dashboard and actual Req HTTP requests.
The test covers create, confirm, submit, duplicate rejection, status, metrics
and cancellation. It does not exercise a real browser WebSocket or GPU.
Ordinary mix test skips this fixture unless CAPIBARA_CI_SIMULATED=1.

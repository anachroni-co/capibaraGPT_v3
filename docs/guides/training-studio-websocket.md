# Desktop WebSocket origin regression
Observed in WSL2: authenticated dashboard rendered at 127.0.0.1:4001 but
LiveView events failed; localhost:4001 worked. Align the Phoenix endpoint
URL with Tauri and explicitly allow only the two HTTP loopback origins at
port 4001. Preserve cookie/session authentication and origin validation.
CI exercises actual WebSocket upgrade for both allowed origins and rejects
a foreign origin. This is a transport test, not a full browser click test.
Until the updated package is installed, use localhost:4001 in a browser
with the desktop process running. No remote compute is needed.

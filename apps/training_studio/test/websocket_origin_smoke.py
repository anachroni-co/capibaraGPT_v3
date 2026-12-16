"""Exercise the actual HTTP upgrade, not a simulated LiveView socket."""
import base64
import os
import socket
import time
import urllib.error
import urllib.request

base = "http://127.0.0.1:4001"
auth = base64.b64encode(("operator:" + os.environ["STUDIO_PASSWORD"]).encode()).decode()
# Check the actual supervised endpoint rather than accepting a different
# listener on the port. The CI nonce is generated for this invocation.
expected = ("capibara-phoenix:" + os.environ["CAPIBARA_DESKTOP_NONCE"]).encode()
for _ in range(120):
    try:
        req = urllib.request.Request(base + "/desktop/ready", headers={"Authorization": "Basic " + auth})
        with urllib.request.urlopen(req, timeout=1) as response:
            assert response.status == 200
            assert response.read(256) == expected, "Unexpected Phoenix readiness response"
        break
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Phoenix readiness HTTP {error.code}") from None
    except OSError:
        time.sleep(0.5)
else:
    raise RuntimeError("Phoenix startup failed")

# Readiness must not be accessible without operator authentication.
try:
    urllib.request.urlopen(base + "/desktop/ready", timeout=2).close()
except urllib.error.HTTPError as error:
    assert error.code == 401, error.code
else:
    raise AssertionError("Unauthenticated readiness unexpectedly allowed")

def upgrade(origin):
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        "GET /live/websocket?vsn=2.0.0 HTTP/1.1\r\n"
        "Host: 127.0.0.1:4001\r\n"
        f"Origin: {origin}\r\n"
        "Connection: Upgrade\r\nUpgrade: websocket\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
        f"Authorization: Basic {auth}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", 4001), timeout=5) as conn:
        conn.sendall(request.encode())
        with conn.makefile("rb") as stream:
            return int(stream.readline().split()[1])

for origin in ("http://127.0.0.1:4001", "http://localhost:4001"):
    assert upgrade(origin) == 101, origin
assert upgrade("http://untrusted.example:4001") == 403
print("Loopback WebSocket upgrades accepted; foreign origin rejected")

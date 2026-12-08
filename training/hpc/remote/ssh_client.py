"""OpenSSH transport. Deployment owns SSH agent and known_hosts."""
import re
import shlex
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class SSHClient:
    host_alias: str
    timeout: int = 30

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.host_alias):
            raise ValueError("Use an administrator-configured SSH host alias")
        if type(self.timeout) is not int or self.timeout < 1:
            raise ValueError("Invalid timeout")

    def run(self, args, *, stdin=None):
        if not args:
            raise ValueError("Missing remote command")
        command = shlex.join(list(args))
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=10", "-o", "ForwardAgent=no",
             "-o", "ClearAllForwardings=yes", "-T", self.host_alias, command],
            input=stdin, text=True, capture_output=True, check=True,
            timeout=self.timeout,
        ).stdout

    def upload_new(self, path, content):
        # Exclusive creation: never overwrite a staged experiment.
        self.run(["sh", "-c", 'umask 077; set -C; cat > "$1"', "sh", path],
                 stdin=content)

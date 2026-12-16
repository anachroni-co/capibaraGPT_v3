"""OpenSSH transport. Deployment owns SSH agent and known_hosts."""
import re
import shlex
import subprocess
import hashlib
import os
import stat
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

    def upload_file_new(self, path, source, *, timeout=1800):
        """Stream bytes to an exclusively created remote file."""
        if type(timeout) is not int or timeout < 1:
            raise ValueError("Invalid transfer timeout")
        command = shlex.join(["sh","-c",'umask 077; set -C; cat > "$1"',"sh",path])
        with open(source,"rb") as stream:
            subprocess.run(["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
                "-o","ConnectTimeout=10","-o","ForwardAgent=no","-o","ClearAllForwardings=yes",
                "-T",self.host_alias,command],stdin=stream,stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,check=True,timeout=timeout)


    def upload_verified_file_new(self, path, source, expected_sha256, *, timeout=1800):
        """Hash the already-open regular local file, then stream it without overwriting."""
        if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256) or type(timeout) is not int or timeout < 1:
            raise ValueError("Invalid verified transfer parameters")
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Expected regular approved input")
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            def identity():
                current = os.fstat(stream.fileno())
                return (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)
            expected = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            if digest.hexdigest() != expected_sha256 or identity() != expected:
                raise ValueError("Approved input changed")
            stream.seek(0)
            command = shlex.join(["sh", "-c",
                'parent=$(dirname -- "$1"); canonical=$(realpath -e -- "$parent") && '
                'test "$canonical" = "$parent" && test ! -e "$1" && test ! -L "$1" && '
                '(umask 077; set -C; cat > "$1")', "sh", path])
            subprocess.run(["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
                "-o","ConnectTimeout=10","-o","ForwardAgent=no","-o","ClearAllForwardings=yes",
                "-T",self.host_alias,command],stdin=stream,stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,check=True,timeout=timeout)
            if identity() != expected:
                raise ValueError("Approved input changed during transfer")

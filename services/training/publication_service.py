"""Explicit, digest-specific publication through the Linux keyring."""
import re
import subprocess
from .github_registry import GitHubRegistry,reconcile
from .worker_lock import worker_lock


def registry_token():
    result=subprocess.run(["/usr/bin/secret-tool","lookup","application",
        "io.anachroni.trainingstudio","credential","github-registry-v1"],
        stdin=subprocess.DEVNULL,stderr=subprocess.DEVNULL,capture_output=False,
        stdout=subprocess.PIPE,timeout=15,check=True)
    token=result.stdout.decode("ascii").rstrip("\n")
    if not re.fullmatch(r"[A-Za-z0-9_]{20,512}",token):
        raise ValueError("Registry credential unavailable")
    return token


class PublicationService:
    def __init__(self,outbox,policy,token_loader=registry_token,registry_factory=GitHubRegistry):
        self.outbox=outbox
        self.policy=policy
        self.token_loader=token_loader
        self.registry_factory=registry_factory

    def execute(self,digest,*,confirmed=False,recovery=False):
        if confirmed is not True or not re.fullmatch(r"[a-f0-9]{64}",digest):
            raise ValueError("Explicit snapshot confirmation required")
        with worker_lock(self.outbox.path):
            self.policy.require()
            state=self.outbox.status(digest)
            if not state or state["state"]!=("PUBLISHING" if recovery else "PENDING"):
                raise ValueError("Unexpected publication state")
            registry=self.registry_factory(self.token_loader(),policy=self.policy)
            try:
                registry.verify_destination()
                if recovery:
                    commit=reconcile(self.outbox,registry,digest)
                else:
                    item=self.outbox.claim_digest(digest)
                    commit,verified=registry.publish(item,allow_create=True)
                    self.outbox.confirm(digest,commit,verified)
                return {"sha256":digest,"state":"PUBLISHED","remote_commit":commit}
            finally:
                registry.client.close()

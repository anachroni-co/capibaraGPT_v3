"""Explicit private-registry publisher; no automatic retries or bulk data."""
import base64
import hashlib
import re
import httpx
from .registry_export import canonical_bytes
from .registry_versions import validate_manifest, manifest_data


class GitHubRegistry:
    def __init__(self, token, client=None, policy=None):
        if not isinstance(token,str) or not token.strip():
            raise ValueError("Registry credential required")
        self.base = "https://api.github.com/repos/anachroni-co/capibara-training-registry"
        self.client = client or httpx.Client(timeout=20, follow_redirects=False, trust_env=False)
        self.policy=policy
        self.headers = {"Authorization":"Bearer "+token,
                        "Accept":"application/vnd.github+json",
                        "X-GitHub-Api-Version":"2022-11-28"}

    def _request(self, method, suffix="", **kwargs):
        if self.policy is not None:
            self.policy.require()
        return self.client.request(method,self.base+suffix,headers=self.headers,**kwargs)

    def verify_destination(self):
        response = self._request("GET")
        response.raise_for_status()
        info = response.json()
        if info.get("private") is not True or info.get("full_name") != "anachroni-co/capibara-training-registry":
            raise ValueError("Registry must be designated private repository")

    def _read_at_head(self,path,expected):
        ref = self._request("GET","/git/ref/heads/main")
        ref.raise_for_status()
        commit = ref.json()["object"]["sha"]
        if not re.fullmatch(r"[a-f0-9]{40}",commit):
            raise ValueError("Invalid registry commit")
        response = self._request("GET","/contents/"+path,params={"ref":commit})
        if response.status_code == 404:
            return None
        response.raise_for_status()
        obj = response.json()
        if obj.get("type") != "file" or obj.get("encoding") != "base64":
            raise ValueError("Unexpected registry content")
        raw = base64.b64decode(obj["content"].replace("\n",""),validate=True)
        if raw != expected:
            raise ValueError("Registry content conflict; never overwrite")
        return commit

    def publish(self,item,*,allow_create):
        manifest = validate_manifest(item["manifest"])
        raw = canonical_bytes(manifest_data(manifest))
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item["sha256"] or manifest.experiment_id != item["experiment_id"]:
            raise ValueError("Publication identity mismatch")
        path = f"experiments/{manifest.experiment_id}/snapshots/{digest}.json"
        self.verify_destination()
        commit = self._read_at_head(path,raw)
        if commit is None:
            if not allow_create:
                raise ValueError("No matching remote content; publication remains unresolved")
            response = self._request("PUT","/contents/"+path,json={
                "message":"registry: publish "+digest,
                "content":base64.b64encode(raw).decode("ascii"),
                "branch":"main"})
            if response.status_code not in (200,201,409,422):
                response.raise_for_status()
            self.verify_destination()
            commit = self._read_at_head(path,raw)
            if commit is None:
                raise ValueError("Publication not verified")
        return commit,digest


def publish_next(outbox,registry):
    registry.verify_destination()
    item = outbox.claim_next()
    if item is None:
        return None
    commit,digest = registry.publish(item,allow_create=True)
    outbox.confirm(item["sha256"],commit,digest)
    return commit


def reconcile(outbox,registry,digest):
    item = outbox.pending_publication(digest)
    if item is None:
        raise ValueError("No unresolved publication")
    commit,verified = registry.publish(item,allow_create=False)
    outbox.confirm(digest,commit,verified)
    return commit

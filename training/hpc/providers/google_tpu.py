"""Read-only TPU allocation preflight. Never provisions or dispatches work."""
from dataclasses import dataclass
import re
from ..compute_router import Capability, Target


@dataclass(frozen=True)
class TPUProfile:
    project: str
    zone: str
    node: str
    accelerator_type: str
    expected_devices: int
    max_chip_minutes: int

    def __post_init__(self):
        for value in (self.project,self.zone,self.node,self.accelerator_type):
            if not isinstance(value,str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}",value):
                raise ValueError("Invalid TPU profile identifier")
        if type(self.expected_devices) is not int or self.expected_devices < 1:
            raise ValueError("Invalid expected device count")
        if type(self.max_chip_minutes) is not int or self.max_chip_minutes < 1:
            raise ValueError("Explicit positive TPU budget required")


class GoogleTPUPreflight:
    """Injected read-only client, separate from training job state."""
    def __init__(self,profile,client):
        self.profile=profile
        self.client=client

    def inspect(self):
        p=self.profile
        name=f"projects/{p.project}/locations/{p.zone}/nodes/{p.node}"
        node=self.client.get_node(name)
        if node.get("name")!=name or node.get("acceleratorType")!=p.accelerator_type:
            raise ValueError("TPU allocation identity mismatch")
        return {"allocation_ready":node.get("state")=="READY",
                "accelerator_type":p.accelerator_type,
                "expected_devices":p.expected_devices,
                "runtime_verified":False,"dispatch_enabled":False}

    def capability(self):
        # Resource readiness is not training readiness.
        return Capability(Target.GOOGLE_TPU,False,frozenset(),frozenset())

    def plan_budget(self,minutes):
        if type(minutes) is not int or minutes < 1:
            raise ValueError("Invalid duration")
        units=self.profile.expected_devices*minutes
        if units > self.profile.max_chip_minutes:
            raise ValueError("TPU planning budget exceeded")
        return units

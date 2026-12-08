"""Uvicorn app factory; all deployment configuration comes from the server."""
import json
import os
from pathlib import Path
from training.hpc.cluster_config import ClusterConfig
from training.hpc.experiment_registry import ExperimentRegistry
from training.hpc.providers.marenostrum5 import MareNostrumProvider
from training.hpc.remote.ssh_client import SSHClient
from .experiment_service import ExperimentStore
from .api import create_app


def app_factory():
    cfg = json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    profile = ClusterConfig(**cfg["cluster"])
    if profile.total_gpu_minutes is None:
        raise ValueError("Configure total_gpu_minutes before enabling submissions")
    transport = SSHClient(cfg["ssh_alias"])
    registry = ExperimentRegistry(cfg["submission_db"])
    return create_app(token=os.environ["CAPIBARA_TRAINING_TOKEN"],
        store=ExperimentStore(cfg["experiment_db"]), profile=profile,
        datasets=cfg["datasets"],
        provider_factory=lambda resolve: MareNostrumProvider(profile, transport, registry, resolve))

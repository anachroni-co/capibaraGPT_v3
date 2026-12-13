"""Uvicorn app factory; all deployment configuration comes from the server."""
import json
import os
from pathlib import Path
from training.hpc.cluster_config import ClusterConfig
from training.hpc.providers.marenostrum5 import MareNostrumProvider
from training.hpc.remote.ssh_client import SSHClient
from .local_database import configured_database
from .api import create_app
from .atomic_journal import AtomicJournal
from .runtime_evidence import RuntimeEvidenceStore
from .sync_outbox import SyncOutbox
from .budget_view import BudgetView
from .accounting_journal import AccountingJournal
from .hpc_profile_view import HPCProfileView


def app_factory():
    cfg = json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    profile = ClusterConfig(**cfg["cluster"])
    if profile.total_gpu_minutes is None:
        raise ValueError("Configure total_gpu_minutes before enabling submissions")
    transport = SSHClient(cfg["ssh_alias"])
    store, registry, _, _ = configured_database(cfg)
    return create_app(token=os.environ["CAPIBARA_TRAINING_TOKEN"],
        store=store, profile=profile,
        datasets=cfg["datasets"],
        atomic_submissions=True, runtime_evidence=RuntimeEvidenceStore(store.path),
        sync_outbox=SyncOutbox(store.path), budget_view=BudgetView(registry,profile), accounting_journal=AccountingJournal(store.path),
        profile_view=HPCProfileView(profile,transport,cfg["datasets"]),
        provider_factory=lambda resolve: MareNostrumProvider(profile, transport, registry, resolve,
            atomic_journal=AtomicJournal(store, registry)))

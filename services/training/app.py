"""Uvicorn app factory; all deployment configuration comes from the server."""
import json
import os
from pathlib import Path
from training.hpc.cluster_config import ClusterConfig
from training.hpc.providers.marenostrum5 import MareNostrumProvider
from training.hpc.remote.ssh_client import SSHClient
from .local_database import configured_database
from .api import create_app
from .evolution_view import EvolutionView
from .evolution_monitor import configured_monitor
from .atomic_journal import AtomicJournal
from .runtime_evidence import RuntimeEvidenceStore
from .sync_outbox import SyncOutbox
from .publication_service import PublicationService
from .budget_view import BudgetView
from .accounting_journal import AccountingJournal
from .hpc_profile_view import HPCProfileView
from .managed_datasets import ManagedDatasets
from .native_inputs import NativeInputs
from .runtime_transfer import configured_runtime_queue
from .dataset_lifecycle import DatasetLifecycle
from .dataset_transfer import DatasetTransfer
from .dataset_queue import DatasetQueue
from .cpu_queue import configured_cpu_queue
from .connectivity import Connectivity, GuardedTransport


def app_factory():
    if os.environ.get('CAPIBARA_CODESPACES_CLIENT')=='1' or os.environ.get('CODESPACES')=='true':
        raise RuntimeError('Production controller disabled in Codespaces')
    cfg = json.loads(Path(os.environ["CAPIBARA_TRAINING_PROFILE"]).read_text())
    profile = ClusterConfig(**cfg["cluster"])
    if profile.total_gpu_minutes is None:
        raise ValueError("Configure total_gpu_minutes before enabling submissions")
    store, registry, ledger, catalog = configured_database(cfg)
    connectivity = Connectivity(store.path)
    transport = GuardedTransport(SSHClient(cfg["ssh_alias"]),connectivity)
    transfer_alias = cfg.get("transfer_ssh_alias")
    transfer_transport = GuardedTransport(SSHClient(transfer_alias), connectivity) if "transfer_ssh_alias" in cfg else None
    managed = None
    lifecycle = None
    if cfg.get('managed_dataset_root'):
        lifecycle = DatasetLifecycle(catalog, DatasetTransfer(catalog,transfer_transport or transport,cfg['managed_dataset_root']))
        managed = ManagedDatasets(catalog,cfg['managed_dataset_root'])
    native = NativeInputs(store.path)
    runtime_queue = configured_runtime_queue(cfg, native, connectivity)
    outbox=SyncOutbox(store.path)
    publication=PublicationService(outbox,connectivity) if cfg.get('github_registry_enabled') is True else None
    runtime_evidence=RuntimeEvidenceStore(store.path)
    monitor=configured_monitor(store,runtime_evidence,cfg)
    return create_app(token=os.environ["CAPIBARA_TRAINING_TOKEN"],
        store=store, profile=profile, evolution_view=EvolutionView(store.path), evolution_monitor=monitor,
        datasets=cfg.get("datasets",{}), managed_datasets=managed, dataset_lifecycle=lifecycle, dataset_queue=DatasetQueue(lifecycle) if lifecycle else None,
        connectivity=connectivity, native_inputs=native, runtime_queue=runtime_queue, cpu_queue=configured_cpu_queue(cfg,ledger,catalog), atomic_submissions=True, runtime_evidence=runtime_evidence,
        sync_outbox=outbox, publication_service=publication, budget_view=BudgetView(registry,profile), accounting_journal=AccountingJournal(store.path),
        profile_view=HPCProfileView(profile,transport,cfg.get("datasets",{}),
            transfer_transport=transfer_transport, transfer_root=cfg.get("managed_dataset_root")),
        provider_factory=lambda resolve: MareNostrumProvider(profile, transport, registry, resolve,
            atomic_journal=AtomicJournal(store, registry)))

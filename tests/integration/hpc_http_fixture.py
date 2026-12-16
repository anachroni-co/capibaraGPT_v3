"""CI-only HTTP fixture. Never imports SSH or submits real compute."""
import os
import json
from pathlib import Path
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from services.training.api import create_app
from services.training.evolution_view import EvolutionView
from services.training.experiment_service import ExperimentStore
from services.training.sync_outbox import SyncOutbox
from services.training.budget_view import BudgetView
from training.hpc.experiment_registry import ExperimentRegistry
from services.training.runtime_evidence import RuntimeEvidenceStore
from services.training.native_inputs import NativeInputs
from services.training.hpc_profile_view import HPCProfileView, _CANDIDATE_PACKAGES


class SimulatedProvider:
    name = "marenostrum5"

    def __init__(self):
        self.jobs = {}
        self.checkpoint_rows = [{"step": 20, "metadata_present": True, "restore_verified": False}]

    def submit(self, experiment_id):
        job = str(1000 + len(self.jobs))
        self.jobs[job] = JobState.RUNNING
        return JobRef(self.name, job)

    def status(self, ref):
        state = self.jobs[ref.scheduler_id]
        return JobStatus(ref, state, state.value)

    def cancel(self, ref):
        self.jobs[ref.scheduler_id] = JobState.CANCELLED

    def runtime_provenance(self, ref):
        self.jobs[ref.scheduler_id]
        return ""

    def accounting(self, ref):
        return {"elapsed_seconds":3600,"allocated_gpus":4,"allocated_gpu_hours":4.0}

    def checkpoints(self, ref):
        return self.checkpoint_rows

    def submit_recovery(self, experiment_id, checkpoint_step):
        assert checkpoint_step == 20
        return self.submit(experiment_id)

    def logs(self, ref, stream):
        self.jobs[ref.scheduler_id]
        return '{"step":1,"loss":2.5,"tokens":128,"tokens_per_second":64.0}\n' if stream == "out" else ""


class SimulatedModuleTransport:
    host_alias = "ci-simulated"

    def run(self, args):
        if args == ["bash", "-lc", "LC_ALL=C TERM=dumb module -t avail 2>&1"]:
            return "python/3.11.5-gcc mkl/2025.2 hdf5/1.14.1-2"
        if args == ["bash", "-lc", 'LC_ALL=C TERM=dumb module show "$1" 2>&1',
                    "studio-module", "python/3.11.5-gcc"]:
            return '/apps/python/3.11.5-gcc.lua:\nprereq("mkl")\nprereq("hdf5")'
        if args[:2] == ["bash", "-lc"] and args[3:] == ["studio-module-preview", "hdf5/1.14.1-2", "mkl/2025.2", "python/3.11.5-gcc"]:
            return ("__CAPIBARA_MODULE_DETAIL__ hdf5/1.14.1-2\n/apps/hdf5/1.14.1-2.lua:\n"
                    "__CAPIBARA_MODULE_DETAIL__ mkl/2025.2\n/apps/mkl/2025.2.lua:\n"
                    "__CAPIBARA_MODULE_DETAIL__ python/3.11.5-gcc\n/apps/python/3.11.5-gcc.lua:\n"
                    'prereq("mkl")\nprereq("hdf5")')
        if args[:4] == ["/venv/python", "-I", "-B", "-c"] and len(args) == 5:
            return json.dumps({"python": "3.11.5", "packages": _CANDIDATE_PACKAGES})
        raise AssertionError("Unexpected simulated command")


def app_factory():
    if os.environ.get("CAPIBARA_CI_SIMULATED") != "1":
        raise RuntimeError("CI fixture only")
    db = Path(os.environ["CAPIBARA_CI_DB"])
    profile = ClusterConfig("ci", "sim", "sim", "/repo", "/venv/python",
                            "/runs", 2, 60, 16, 128, 480)
    store, runtime = ExperimentStore(db), RuntimeEvidenceStore(db)
    provider = SimulatedProvider()
    monitor = None
    if os.environ.get("CAPIBARA_CI_EVOLUTION_ONLY") == "1":
        from evolution_seed import seed_evolution
        monitor = seed_evolution(store, runtime, provider)
    return create_app(token=os.environ["TRAINING_API_TOKEN"],
                      store=store, profile=profile, evolution_view=EvolutionView(db), evolution_monitor=monitor,
                      datasets={"ci-corpus": "/simulated/tokens"},
                      provider_factory=lambda _: provider, enable_remote_resume=True,
                      native_inputs=NativeInputs(db),
                      profile_view=HPCProfileView(profile, SimulatedModuleTransport(), {}),
                      budget_view=BudgetView(ExperimentRegistry(db),profile), sync_outbox=SyncOutbox(db), runtime_evidence=runtime)

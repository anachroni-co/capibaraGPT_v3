"""CI-only HTTP fixture. Never imports SSH or submits real compute."""
import os
import json
from dataclasses import asdict
from pathlib import Path
from training.hpc.cluster_config import ClusterConfig
from training.hpc.compute_provider import JobRef, JobState, JobStatus
from services.training.api import create_app
from services.training.experiment_service import ExperimentStore
from services.training.sync_outbox import SyncOutbox
from services.training.budget_view import BudgetView
from training.hpc.experiment_registry import ExperimentRegistry
from services.training.runtime_evidence import RuntimeEvidenceStore
from services.training.native_inputs import NativeInputs
from services.training.hpc_profile_view import HPCProfileView, _CANDIDATE_PACKAGES
from scan_profiles.catalog import ScanProfileCatalog, runtime_identity, validate_target
from scan_profiles.policy import ScanProfileKey
from scan_profiles.distributed import SCHEME, paired_order


class SimulatedProvider:
    name = "marenostrum5"

    def __init__(self):
        self.jobs = {}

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
        return [{"step": 20, "metadata_present": True, "restore_verified": False}]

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


def seed_scan_profiles(db):
    """Deterministic CI-only measurements; never claim hardware performance."""
    catalog = ScanProfileCatalog(db)
    versions = {"jax": "0.4.38", "jaxlib": "0.4.38", "libtpu": None}
    env = dict(platform="gpu", device_kind="CI simulated GPU", revision="a" * 40,
               runtime_id="ci-simulated", versions=versions, process_count=1, device_count=1)
    key = ScanProfileKey(env["platform"], env["device_kind"], runtime_identity(env["runtime_id"], versions),
                         1, 16, 4, 8, "float32")
    target = dict(schema_version=1, key=asdict(key), environment=env, coefficient_budget=4096,
                  requested_chunks=[4, 8], repetitions=3)
    _, _, plans = validate_target(target)
    rows = []
    for plan, seconds in zip(plans, (1., .8, .7)):
        counts = dict(argument_size_in_bytes=100, output_size_in_bytes=50, temp_size_in_bytes=200,
                      alias_size_in_bytes=20, estimated_data_bytes=330)
        rows.append(dict(candidate=f"xla_{plan.mode}_{plan.chunk_size}", plan=asdict(plan),
                         validated=True, seconds=[seconds] * 3, median_seconds=seconds,
                         min_seconds=seconds, max_seconds=seconds, compiler_memory=counts))
    labels = [r["candidate"] for r in rows]
    for seed in range(3):
        report = dict(profile_target=target, key=target["key"], seed=seed, coefficient_budget=4096,
                      tolerance=2e-5, native_evidence=None, peak_memory_bytes=None, measurements=rows,
                      round_order=[labels[i:] + labels[:i] for i in range(3)])
        catalog.import_report(json.dumps(report).encode())
    distributed = dict(target, schema_version=2, environment={**env, "device_count": 2},
                       topology=dict(scheme=SCHEME, execution_class="gpu_hardware", axis="data",
                                     local_device_count=2, global_device_count=2, global_batch=2,
                                     devices=[dict(id=i, process_index=0, device_kind=env["device_kind"],
                                                   coords=None, core_on_chip=None) for i in range(2)]))
    def pair(first, second, a, b):
        return dict(validated=True, round_order=paired_order(first, second, 3),
                    series={first: dict(seconds=[a] * 3, median_seconds=a),
                            second: dict(seconds=[b] * 3, median_seconds=b)})
    for seed in range(3):
        report = dict(profile_target=distributed, key=target["key"], seed=seed, coefficient_budget=4096,
                      tolerance=2e-5, native_evidence=None, peak_memory_bytes=None, measurements=rows,
                      round_order=[labels[i:] + labels[:i] for i in range(3)],
                      collective=dict(logical_payload_bytes_per_device=128,
                                      pair=pair("pmean", "local_control", .1, .05)),
                      scaling=dict(global_batch=2, reference_device_id=0,
                                   pair=pair("single_device_vmap", "multi_device_pmap", 2., 1.)),
                      allocator_before=[dict(device_id=i, stats=None) for i in range(2)],
                      allocator_after=[dict(device_id=i, stats=None) for i in range(2)])
        catalog.import_report(json.dumps(report).encode())
    return catalog


def app_factory():
    if os.environ.get("CAPIBARA_CI_SIMULATED") != "1":
        raise RuntimeError("CI fixture only")
    db = Path(os.environ["CAPIBARA_CI_DB"])
    profile = ClusterConfig("ci", "sim", "sim", "/repo", "/venv/python",
                            "/runs", 2, 60, 16, 128, 480)
    return create_app(token=os.environ["TRAINING_API_TOKEN"],
                      store=ExperimentStore(db), profile=profile,
                      datasets={"ci-corpus": "/simulated/tokens"},
                      provider_factory=lambda _: SimulatedProvider(), enable_remote_resume=True,
                      native_inputs=NativeInputs(db), scan_profiles=seed_scan_profiles(db),
                      profile_view=HPCProfileView(profile, SimulatedModuleTransport(), {}),
                      budget_view=BudgetView(ExperimentRegistry(db),profile), sync_outbox=SyncOutbox(db), runtime_evidence=RuntimeEvidenceStore(db))

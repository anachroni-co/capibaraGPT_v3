"""Private Training Studio control API. No GPU dependencies required."""
from dataclasses import asdict
import logging
import sqlite3
from collections import OrderedDict
from threading import Lock
from fastapi import Depends, FastAPI, HTTPException, Query
from training.hpc.compute_provider import JobRef
from training.hpc.experiment_config import ExperimentConfig
from training.hpc.providers.marenostrum5 import Allocation
from .authentication import require_token
from .worker_status import worker_status
from .hpc_profile_view import valid_module_name, valid_module_selection
from .schemas import ExperimentRequest, RecoveryRequest
from .metrics_service import parse_metrics
from .experiment_analysis import summarize
from .registry_export import export_manifest
from .runtime_evidence import RuntimeEvidenceStore
from .registry_export_v2 import export_v2, collect_attempt
from .remote_coordinator import RemoteCoordinator, CoordinatedProvider
from .research_dashboard import research_series, comparability

logger = logging.getLogger(__name__)


def create_app(*, token, store, profile, datasets, provider_factory, enable_remote_resume=False, atomic_submissions=False, runtime_evidence=None, sync_outbox=None, budget_view=None, accounting_journal=None, profile_view=None, managed_datasets=None, dataset_lifecycle=None, dataset_queue=None, cpu_queue=None, connectivity=None, publication_service=None, native_inputs=None, runtime_queue=None, evolution_view=None, evolution_monitor=None):
    """datasets maps approved catalog IDs to staged paths; configuration is trusted."""
    app = FastAPI(title="Capibara Training API", version="0.1.0",
                  dependencies=[Depends(require_token(token))],
                  docs_url=None, redoc_url=None, openapi_url=None)
    catalog = dict(datasets)
    reviewed_previews = OrderedDict()
    preview_lock = Lock()

    def resolve(ident):
        spec = ExperimentRequest.model_validate(store.get(ident)["specification"])
        model = spec.model_dump(exclude={"dataset_id", "nodes", "minutes"})
        cfg = ExperimentConfig(dataset_dir=managed_datasets.resolve(spec.dataset_id) if managed_datasets else catalog[spec.dataset_id],
            dataset_manifest_sha256=spec.dataset_id if managed_datasets else None,
            checkpoint_dir=f"{profile.experiment_root}/{ident}/checkpoints", **model)
        return cfg, Allocation(spec.nodes, spec.minutes)

    coordinator = RemoteCoordinator()
    provider = CoordinatedProvider(provider_factory(resolve), coordinator)

    def get(ident):
        try:
            return store.get(ident)
        except KeyError:
            raise HTTPException(404, "Experiment not found") from None

    def ref(ident):
        get(ident)
        attempts = store.attempts(ident)
        if not attempts or not attempts[-1]["job_id"]:
            raise HTTPException(409, "No confirmed scheduler job for latest attempt")
        return JobRef(provider.name, attempts[-1]["job_id"])

    def require_online():
        if connectivity is not None and not connectivity.enabled():
            raise HTTPException(409,"Offline mode: remote operation disabled")

    @app.get("/connectivity")
    def connectivity_status():
        return connectivity.describe() if connectivity else {"remote_enabled":True,"reachability":"not_checked","scope":"legacy_unmanaged"}

    @app.post("/connectivity")
    def change_connectivity(request: dict):
        if connectivity is None:
            raise HTTPException(409,"Connectivity policy unavailable")
        if set(request)!={"remote_enabled"} or type(request["remote_enabled"]) is not bool:
            raise HTTPException(422,"Explicit Boolean permission required")
        return connectivity.set(request["remote_enabled"])

    @app.get("/desktop/ready")
    def desktop_ready():
        import os
        from fastapi.responses import PlainTextResponse
        nonce=os.environ.get("CAPIBARA_DESKTOP_NONCE","")
        if len(nonce)!=64:
            raise HTTPException(404,"Desktop readiness disabled")
        return PlainTextResponse("capibara-api:"+nonce)

    @app.get("/schema")
    def schema():
        return app.openapi()

    @app.get("/evolution/checkpoints")
    def evolution_checkpoints(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        if evolution_view is None:
            raise HTTPException(409, "Evolution view unavailable")
        try:
            return evolution_view.checkpoints(limit, offset)
        except (sqlite3.Error, ValueError, KeyError, TypeError, RecursionError, OverflowError):
            raise HTTPException(503, "Evolution inventory unavailable") from None

    @app.post("/evolution/rank")
    def evolution_rank(request: dict):
        if evolution_view is None:
            raise HTTPException(409, "Evolution view unavailable")
        try:
            return evolution_view.rank(request)
        except (ValueError, OverflowError, RecursionError):
            raise HTTPException(422, "Invalid protocol or selected evidence") from None
        except (sqlite3.Error, KeyError, TypeError):
            raise HTTPException(503, "Evolution ranking unavailable") from None

    @app.get("/clusters")
    def clusters():
        return [{"id": provider.name, "max_nodes": profile.max_nodes,
                 "max_minutes": profile.max_minutes, "devices_per_node": 4}]

    @app.get("/budget")
    def budget(limit: int = Query(50,ge=1,le=100), offset: int = Query(0,ge=0)):
        if budget_view is None:
            raise HTTPException(409,"Budget view unavailable")
        return budget_view.snapshot(limit,offset)

    @app.get("/budget/estimate")
    def budget_estimate(nodes: int = Query(...,ge=1), minutes: int = Query(...,ge=1)):
        if budget_view is None:
            raise HTTPException(409,"Budget view unavailable")
        try:
            return budget_view.estimate(nodes,minutes)
        except ValueError:
            raise HTTPException(422,"Allocation exceeds profile") from None

    @app.get("/hpc/profile")
    def hpc_profile():
        if profile_view is None:
            raise HTTPException(409,"Profile view unavailable")
        return profile_view.describe()

    @app.post("/hpc/preflight")
    def hpc_preflight():
        require_online()
        if profile_view is None:
            raise HTTPException(409,"Profile view unavailable")
        try:
            return coordinator.read((provider.name,"preflight"),profile_view.preflight,cache=False)
        except Exception:
            raise HTTPException(503,"Diagnostic unavailable") from None

    @app.post("/hpc/discovery")
    def hpc_discovery():
        require_online()
        if profile_view is None:
            raise HTTPException(409,"Profile view unavailable")
        try:
            return coordinator.read((provider.name,"discovery"),profile_view.discover,cache=False)
        except Exception:
            raise HTTPException(503,"Discovery unavailable") from None

    @app.post("/hpc/software")
    def hpc_software():
        require_online()
        if profile_view is None:
            raise HTTPException(409,"Profile view unavailable")
        try:
            return coordinator.read((provider.name,"software"),profile_view.software,cache=False)
        except Exception:
            raise HTTPException(503,"Software inventory unavailable") from None

    @app.post("/hpc/module-details")
    def hpc_module_details(request: dict):
        require_online()
        if profile_view is None:
            raise HTTPException(409, "Profile view unavailable")
        if set(request) != {"module"} or not valid_module_name(request["module"]):
            raise HTTPException(422, "Select an explicit supported module version")
        name = request["module"]
        try:
            return coordinator.read((provider.name, "module-details", name),
                                    lambda: profile_view.inspect_module(name), cache=False)
        except Exception:
            raise HTTPException(503, "Module metadata unavailable") from None

    @app.post("/hpc/module-preview")
    def hpc_module_preview(request: dict):
        require_online()
        if profile_view is None:
            raise HTTPException(409, "Profile view unavailable")
        if set(request) != {"modules"} or not valid_module_selection(request["modules"]):
            raise HTTPException(422, "Select one to eight distinct supported module versions")
        names = sorted(request["modules"])
        try:
            return coordinator.read((provider.name, "module-preview", tuple(names)),
                                    lambda: profile_view.preview_modules(names), cache=False)
        except Exception:
            raise HTTPException(503, "Module preview unavailable") from None

    @app.post("/hpc/transfer-diagnostics")
    def hpc_transfer_diagnostics():
        require_online()
        if profile_view is None:
            raise HTTPException(409, "Profile view unavailable")
        try:
            return coordinator.read((provider.name, "transfer-diagnostics"),
                                    profile_view.transfer_diagnostics, cache=False)
        except Exception:
            raise HTTPException(503, "Transfer diagnostic unavailable") from None

    @app.post("/hpc/runtime-inventory")
    def hpc_runtime_inventory():
        require_online()
        if profile_view is None:
            raise HTTPException(409, "Profile view unavailable")
        try:
            return coordinator.read((provider.name, "runtime-inventory"),
                                    profile_view.runtime_inventory, cache=False)
        except Exception:
            raise HTTPException(503, "Runtime inventory unavailable") from None

    @app.get("/runtime/wheelhouses")
    def runtime_wheelhouses(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        return {"enabled": native_inputs is not None,
                "wheelhouses": native_inputs.wheelhouses(limit, offset) if native_inputs else []}

    @app.get("/source/revisions")
    def source_revisions(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        return {"enabled": native_inputs is not None,
                "sources": native_inputs.sources(limit, offset) if native_inputs else []}

    @app.get("/runtime/transfers")
    def runtime_transfers(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        targets = runtime_queue.targets() if runtime_queue else {}
        return {"enabled": runtime_queue is not None,
                "tasks": runtime_queue.list(limit, offset) if runtime_queue else [],
                "target": targets.get("wheelhouse"), "source_target": targets.get("source")}

    @app.post("/runtime/transfers", status_code=202)
    def enqueue_runtime_transfer(request: dict):
        require_online()
        if runtime_queue is None:
            raise HTTPException(409, "Runtime transfer profile unavailable")
        if set(request) != {"input_id", "confirmed", "quota_reviewed"}:
            raise HTTPException(422, "Explicit transfer and quota confirmation required")
        try:
            task = runtime_queue.enqueue(request["input_id"], confirmed=request["confirmed"],
                                         quota_reviewed=request["quota_reviewed"])
        except (ValueError, TypeError):
            raise HTTPException(422, "Runtime transfer request rejected") from None
        return {"task_id": task, "state": "QUEUED"}

    @app.post("/runtime/transfers/{task}/verify", status_code=202)
    def verify_runtime_transfer(task: int, request: dict):
        require_online()
        if runtime_queue is None:
            raise HTTPException(409, "Runtime transfer profile unavailable")
        if request != {"remote_stopped": True} or request.get("remote_stopped") is not True:
            raise HTTPException(422, "Confirm previous remote process stopped")
        try:
            runtime_queue.request_verify(task, remote_stopped=True)
        except ValueError:
            raise HTTPException(409, "Runtime transfer not eligible for verification") from None
        return {"task_id": task, "state": "QUEUED"}

    @app.get("/hpc/query-coordinator")
    def query_coordinator():
        return coordinator.stats()

    @app.get("/dataset-lifecycle")
    def dataset_lifecycle_list(limit: int=Query(50,ge=1,le=100),offset: int=Query(0,ge=0)):
        if dataset_lifecycle is None:
            return {"enabled":False,"datasets":[]}
        return {"enabled":True,"datasets":dataset_lifecycle.list(limit,offset)}

    @app.get("/dataset-tasks")
    def dataset_tasks(limit: int=Query(50,ge=1,le=100),offset: int=Query(0,ge=0)):
        return {"enabled":dataset_queue is not None,"tasks":dataset_queue.list(limit,offset) if dataset_queue else []}

    @app.post("/dataset-tasks/{digest}/{action}",status_code=202)
    def queue_dataset_task(digest: str,action: str):
        if dataset_queue is None:
            raise HTTPException(409,"Dataset queue disabled")
        try:
            return {"task_id":dataset_queue.enqueue(digest,action),"state":"QUEUED"}
        except ValueError:
            raise HTTPException(409,"Dataset operation rejected") from None

    @app.post("/workers/dataset/{task_id}/reconcile")
    def reconcile_dataset_task(task_id: int, request: dict):
        if dataset_queue is None or task_id<1:
            raise HTTPException(409,"Dataset task unavailable")
        if request!={"confirmed":True} or request.get("confirmed") is not True:
            raise HTTPException(422,"Explicit confirmation required")
        try:
            return {"task_id":dataset_queue.reconcile_committed(task_id),"state":"COMPLETED"}
        except ValueError:
            raise HTTPException(409,"No matching receipt or worker busy") from None

    @app.post("/workers/dataset/{task_id}/resume",status_code=202)
    def resume_dataset_task(task_id: int,request: dict):
        require_online()
        if dataset_queue is None or task_id<1:
            raise HTTPException(409,"Dataset task unavailable")
        if request!={"remote_stopped":True} or request.get("remote_stopped") is not True:
            raise HTTPException(422,"Confirm previous remote transfer stopped")
        try:
            return {"task_id":dataset_queue.request_resume(task_id,remote_stopped=True),"state":"RESUME_AUTHORIZED"}
        except ValueError:
            raise HTTPException(409,"Resume rejected or worker busy") from None

    @app.post("/workers/cpu/{task_id}/reconcile")
    def reconcile_cpu_task(task_id: int,request: dict):
        if cpu_queue is None or task_id<1:
            raise HTTPException(409,"CPU task unavailable")
        if request!={"confirmed":True} or request.get("confirmed") is not True:
            raise HTTPException(422,"Explicit confirmation required")
        try:
            return {"task_id":cpu_queue.reconcile_committed(task_id),"state":"COMPLETED"}
        except (ValueError,OSError,KeyError):
            raise HTTPException(409,"Verified CPU receipts unavailable or worker busy") from None

    @app.get("/workers/status")
    def local_worker_status():
        return worker_status(store.path)

    @app.get("/cpu/options")
    def cpu_options():
        return {"enabled":cpu_queue is not None,**(cpu_queue.options() if cpu_queue else {})}

    @app.get("/cpu/tasks")
    def cpu_tasks(limit: int=Query(50,ge=1,le=100),offset: int=Query(0,ge=0)):
        return {"tasks":cpu_queue.list(limit,offset) if cpu_queue else []}

    @app.post("/cpu/tasks",status_code=202)
    def queue_cpu_task(request: dict):
        if cpu_queue is None:
            raise HTTPException(409,"CPU preparation disabled")
        if set(request)!={"documents","model","shard_tokens"}:
            raise HTTPException(422,"Invalid preparation request")
        try:
            return cpu_queue.enqueue(**request)
        except (ValueError,TypeError):
            raise HTTPException(422,"Invalid approved input selection") from None

    @app.get("/datasets")
    def dataset_list():
        return [{"id": ident} for ident in (managed_datasets.ids() if managed_datasets else sorted(catalog))]

    @app.post("/experiments", status_code=201)
    def create(spec: ExperimentRequest):
        if managed_datasets:
            try:
                managed_datasets.resolve(spec.dataset_id)
            except ValueError:
                raise HTTPException(422,"Dataset not handed off to GPFS") from None
        elif spec.dataset_id not in catalog:
            raise HTTPException(422, "Unknown dataset")
        if spec.nodes > profile.max_nodes or spec.minutes > profile.max_minutes:
            raise HTTPException(422, "Allocation limit exceeded")
        if spec.seq_len > {"small": 512, "medium": 1024, "large": 2048}[spec.preset]:
            raise HTTPException(422, "Sequence length exceeds preset")
        return store.create(spec.model_dump())

    @app.get("/experiments")
    def experiments(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        return store.list(limit, offset)

    @app.get("/experiments/{ident}")
    def detail(ident: str):
        return get(ident)

    @app.post("/experiments/{ident}/submit")
    def submit(ident: str):
        require_online()
        get(ident)
        if not atomic_submissions and not store.claim(ident):
            raise HTTPException(409, "Already submitted or requires reconciliation")
        try:
            job = provider.submit(ident)
            if not atomic_submissions:
                store.submitted(ident, job.scheduler_id)
        except Exception:
            if atomic_submissions and get(ident)["state"] == "DRAFT":
                raise HTTPException(409, "Submission rejected before reservation") from None
            logger.exception("Submission requires reconciliation: %s", ident)
            raise HTTPException(503, "Submission not confirmed; operator reconciliation required") from None
        return get(ident)

    @app.get("/experiments/{ident}/status")
    def status(ident: str):
        require_online()
        job = ref(ident)
        try:
            observed = provider.status(job)
            if observed.ref != job:
                raise ValueError('Scheduler returned a mismatched job')
            store.observe(ident, job.scheduler_id, observed.state.value)
            return asdict(observed)
        except Exception:
            raise HTTPException(503, "Scheduler unavailable") from None

    @app.post("/experiments/{ident}/cancel", status_code=202)
    def cancel(ident: str):
        require_online()
        job = ref(ident)
        try:
            provider.cancel(job)
        except Exception:
            raise HTTPException(503, "Cancellation not confirmed") from None
        return {"job_id": job.scheduler_id, "cancellation_requested": True}

    @app.get("/clusters/{cluster_id}/health")
    def health(cluster_id: str):
        require_online()
        if cluster_id != provider.name:
            raise HTTPException(404, "Cluster not found")
        try:
            return provider.health()
        except Exception:
            raise HTTPException(503, "Connection or scheduler tools unavailable") from None

    @app.get("/experiments/{ident}/logs")
    def logs(ident: str, stream: str = Query("out", pattern="^(out|err)$")):
        require_online()
        job = ref(ident)
        try:
            content = provider.logs(job, stream)
            return {"stream": stream, "text": content[-65536:], "snapshot": True}
        except Exception:
            raise HTTPException(503, "Log snapshot unavailable") from None

    @app.get("/experiments/{ident}/metrics")
    def metrics(ident: str):
        require_online()
        job = ref(ident)
        devices = get(ident)["specification"]["nodes"] * 4
        try:
            points = parse_metrics(provider.logs(job, "out"), devices)
            return {"points": points, "snapshot": True, "allocated_gpus": devices}
        except Exception:
            raise HTTPException(503, "Metrics snapshot unavailable") from None

    @app.get("/experiments/{ident}/checkpoints")
    def checkpoints(ident: str):
        require_online()
        job = ref(ident)
        try:
            markers = provider.checkpoints(job)
        except Exception:
            raise HTTPException(503, "Checkpoint inventory unavailable") from None
        result = {"checkpoints": markers, "restore_verified": False}
        if evolution_monitor is not None:
            try:
                result["evolution"] = evolution_monitor.observe(ident, job, markers)
            except ValueError:
                result["evolution"] = {"status": "rejected", "submission_authorized": False,
                                       "promotion_authorized": False}
            except Exception:
                result["evolution"] = {"status": "unavailable", "submission_authorized": False,
                                       "promotion_authorized": False}
        return result

    @app.get("/experiments/{ident}/accounting")
    def accounting(ident: str):
        require_online()
        job = ref(ident)
        try:
            return {"accounting": provider.accounting(job)}
        except Exception:
            raise HTTPException(503, "Scheduler accounting unavailable") from None

    @app.post("/experiments/{ident}/attempts/{number}/reconcile-accounting")
    def reconcile_accounting(ident: str, number: int):
        require_online()
        get(ident)
        if accounting_journal is None:
            raise HTTPException(409,"Accounting reconciliation disabled")
        selected=next((a for a in store.attempts(ident) if a["number"]==number),None)
        if not selected or not selected["job_id"]:
            raise HTTPException(409,"No confirmed attempt")
        job=JobRef(provider.name,selected["job_id"])
        try:
            observed, allocation=provider.fresh_accounting(job)
            result=accounting_journal.record(ident,number,job,observed,allocation)
        except ValueError:
            raise HTTPException(409,"Accounting evidence incomplete or conflicting") from None
        except Exception:
            raise HTTPException(503,"Scheduler accounting unavailable") from None
        return result

    @app.get("/experiments/{ident}/reconciled-accounting")
    def reconciled_accounting(ident: str):
        get(ident)
        if accounting_journal is None:
            raise HTTPException(409,"Accounting reconciliation disabled")
        return {"observations":accounting_journal.list(ident)}

    @app.get("/research/comparison")
    def research_comparison(ids: list[str] = Query(..., min_length=2, max_length=4)):
        require_online()
        if len(set(ids)) != len(ids):
            raise HTTPException(422,"Select distinct experiments")
        selected=[]
        for ident in ids:
            exp=get(ident)
            job=ref(ident)
            attempt=next(a for a in store.attempts(ident) if a["job_id"]==job.scheduler_id)
            selected.append((exp,job,attempt))
        rows=[]
        for exp,job,attempt in selected:
            observations=runtime_evidence.list(exp["id"]) if runtime_evidence else []
            evidence=next((e for e in observations if e["attempt"]==attempt["number"]),None)
            try:
                points=parse_metrics(provider.logs(job,"out"),exp["specification"]["nodes"]*4)
                row=research_series(exp,attempt,points,evidence)
            except Exception:
                row=research_series(exp,attempt,[],evidence)
                row["error"]="Metrics unavailable"
            rows.append(row)
        return {"series":rows,"comparability":comparability(rows),
                "warning":"Training loss snapshots, not validation scores; throughput cost is estimated, not billed"}

    @app.get("/comparison")
    def compare(ids: list[str] = Query(..., min_length=2, max_length=4)):
        require_online()
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "Select distinct experiments")
        # Validate all references before any remote I/O.
        selected = [(get(ident), ref(ident)) for ident in ids]
        result = []
        for exp, job in selected:
            try:
                points = parse_metrics(provider.logs(job, "out"),
                                       exp["specification"]["nodes"] * 4)
                result.append({"id": exp["id"], "specification": exp["specification"],
                               "summary": summarize(points)})
            except Exception:
                result.append({"id": exp["id"], "specification": exp["specification"],
                               "summary": None, "error": "Metrics unavailable"})
        return {"experiments": result,
                "warning": "Recent snapshots only; loss is not directly comparable across different datasets or steps"}

    @app.get("/experiments/{ident}/attempts")
    def attempts(ident: str):
        get(ident)
        return {"attempts": store.attempts(ident), "remote_resume_enabled": enable_remote_resume}

    @app.post("/experiments/{ident}/recover")
    def recover(ident: str, request: RecoveryRequest):
        require_online()
        get(ident)
        if not enable_remote_resume:
            raise HTTPException(409, "Remote recovery disabled by deployment")
        try:
            if not atomic_submissions:
                store.claim_recovery(ident, request.checkpoint_step)
        except ValueError:
            raise HTTPException(409, "Recovery not eligible or already claimed") from None
        try:
            job = provider.submit_recovery(ident, request.checkpoint_step)
            if job.provider != provider.name:
                raise ValueError("Unexpected provider")
            if not atomic_submissions:
                store.recovery_submitted(ident, job.scheduler_id)
        except Exception:
            if atomic_submissions and len(store.attempts(ident)) < 2:
                raise HTTPException(409, "Recovery rejected before reservation") from None
            logger.exception("Recovery requires reconciliation: %s", ident)
            raise HTTPException(503, "Recovery not confirmed; reconciliation required") from None
        return {"attempts": store.attempts(ident)}

    @app.post("/experiments/{ident}/recover/reconcile")
    def reconcile_recovery(ident: str):
        get(ident)
        attempts = store.attempts(ident)
        if not attempts or attempts[-1]["number"] != 2:
            raise HTTPException(409, "No recovery attempt")
        if attempts[-1]["job_id"]:
            return {"attempts": attempts}
        if attempts[-1]["state"] != "SUBMITTING":
            raise HTTPException(409, "No pending recovery")
        try:
            job = provider.reconcile_recovery(ident, 2)
            if job is None or job.provider != provider.name:
                raise HTTPException(409, "No durable receipt; manual reconciliation required")
            store.recovery_submitted(ident, job.scheduler_id)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, "Recovery reconciliation unavailable") from None
        return {"attempts": store.attempts(ident)}

    @app.post("/experiments/{ident}/attempts/{number}/runtime-evidence")
    def ingest_runtime(ident: str, number: int):
        require_online()
        get(ident)
        if runtime_evidence is None:
            raise HTTPException(409, "Runtime evidence disabled")
        selected = next((a for a in store.attempts(ident) if a["number"] == number), None)
        if not selected or not selected["job_id"]:
            raise HTTPException(409, "No confirmed attempt")
        job = JobRef(provider.name, selected["job_id"])
        try:
            text = provider.runtime_provenance(job)
            result = runtime_evidence.ingest(ident, number, job.scheduler_id, text)
        except ValueError:
            raise HTTPException(409, "Runtime evidence rejected") from None
        except Exception:
            raise HTTPException(503, "Runtime evidence unavailable") from None
        return {"evidence":result}

    @app.get("/experiments/{ident}/runtime-evidence")
    def list_runtime(ident: str):
        get(ident)
        if runtime_evidence is None:
            raise HTTPException(409, "Runtime evidence disabled")
        return {"observations":runtime_evidence.list(ident)}

    @app.get("/registry/publications")
    def publications(limit: int=Query(50,ge=1,le=100),offset: int=Query(0,ge=0)):
        return {"enabled":publication_service is not None,"items":sync_outbox.list(limit,offset) if sync_outbox else []}

    @app.post("/registry/publications/{digest}/{action}")
    def publish_snapshot(digest: str,action: str,request: dict):
        require_online()
        if publication_service is None or action not in ("publish","reconcile"):
            raise HTTPException(409,"Registry publication unavailable")
        if request!={"confirmed":True} or request.get("confirmed") is not True:
            raise HTTPException(422,"Explicit confirmation required")
        try:
            return publication_service.execute(digest,confirmed=True,recovery=action=="reconcile")
        except Exception:
            raise HTTPException(409,"Publication not confirmed; inspect local state before another action") from None

    @app.get("/experiments/{ident}/registry-export")
    def registry_export(ident: str):
        exp = get(ident)
        try:
            return export_manifest(exp, store.attempts(ident), provider.name)
        except ValueError:
            raise HTTPException(409, "Experiment cannot be exported with registry schema v1") from None

    def snapshot_v2(ident):
        exp=get(ident)
        attempts=store.attempts(ident)
        evidence={r["attempt"]:r for r in runtime_evidence.list(ident)} if runtime_evidence else {}
        observations=[]
        for a in attempts:
            if a["job_id"]:
                observations.append(collect_attempt(provider,JobRef(provider.name,a["job_id"]),
                    a["number"],exp["specification"]["nodes"]*4,evidence.get(a["number"])))
        try:
            return export_v2(exp,attempts,provider.name,observations)
        except ValueError:
            raise HTTPException(409,"Scientific snapshot rejected") from None

    @app.post("/experiments/{ident}/evolution/reconcile")
    def evolution_reconcile(ident: str):
        require_online()
        get(ident)
        if evolution_monitor is None:
            raise HTTPException(409, "Evolution monitor disabled")
        # Explicit historical backfill using existing validated export and
        # confirmed attempt observations. Request supplies no descriptors.
        try:
            envelope = snapshot_v2(ident)
            return evolution_monitor.reconcile_snapshot(envelope)
        except HTTPException:
            raise
        except ValueError:
            raise HTTPException(409, "Evolution reconciliation rejected; review local descriptors") from None
        except Exception:
            raise HTTPException(503, "Evolution reconciliation unavailable") from None

    @app.get("/experiments/{ident}/registry-export-v2")
    def registry_export_v2(ident: str):
        require_online()
        envelope = snapshot_v2(ident)
        with preview_lock:
            key = (ident, envelope["sha256"])
            reviewed_previews[key] = envelope
            reviewed_previews.move_to_end(key)
            while len(reviewed_previews) > 16:
                reviewed_previews.popitem(last=False)
        return envelope

    @app.post("/experiments/{ident}/registry-queue-reviewed")
    def registry_queue_reviewed(ident: str, envelope: dict):
        get(ident)
        if sync_outbox is None:
            raise HTTPException(409, "Publication queue disabled")
        sha = envelope.get("sha256")
        if not isinstance(sha, str):
            raise HTTPException(422, "Snapshot digest required")
        with preview_lock:
            original = reviewed_previews.get((ident, sha))
        if original is None or envelope != original:
            raise HTTPException(409, "Preview expired or changed; regenerate and review")
        key = sync_outbox.enqueue(original)
        return {"sha256": key, "publication": sync_outbox.status(key)}

    @app.post("/experiments/{ident}/registry-queue-v2")
    def registry_queue_v2(ident: str):
        require_online()
        if sync_outbox is None:
            raise HTTPException(409,"Publication queue disabled")
        envelope=snapshot_v2(ident)
        key=sync_outbox.enqueue(envelope)
        return {"sha256":key,"publication":sync_outbox.status(key)}

    @app.get("/experiments/{ident}/history")
    def history(ident: str):
        get(ident)
        return {"events": provider.history(ident)}

    @app.post("/experiments/{ident}/reconcile")
    def reconcile(ident: str):
        exp = get(ident)
        if exp["state"] == "SUBMITTED":
            return exp
        if exp["state"] != "SUBMITTING":
            raise HTTPException(409, "No pending submission")
        job = provider.reconcile_confirmed(ident)
        if job is None:
            raise HTTPException(409, "No durable scheduler acknowledgement; manual reconciliation required")
        try:
            store.submitted(ident, job.scheduler_id)
        except RuntimeError:
            current = get(ident)
            if current["job_id"] != job.scheduler_id:
                raise HTTPException(409, "Conflicting submission state") from None
        return get(ident)

    return app

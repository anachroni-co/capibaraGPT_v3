"""Curated safety mutation testing in disposable source copies.

Only assertion/test failures count as killed; collection failures and timeouts
are infrastructure errors. Never mutate the working tree or run remote jobs.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = [
    ("discovery-user-binding", "services/training/hpc_profile_view.py",
     "if owner!=user:", "if False:",
     "tests/unit/test_hpc_profile_view.py"),
    ("budget-overrun", "training/hpc/experiment_registry.py",
     "if used + gpu_minutes > budget:", "if False:",
     "tests/unit/test_hpc_submission_safety.py"),
    ("duplicate-processing", "services/training/processing_ledger.py",
     "ON CONFLICT(operation_key) DO NOTHING", "ON CONFLICT(operation_key) DO UPDATE SET target=excluded.target",
     "tests/unit/test_hpc_processing_ledger.py"),
    ("manifest-tampering", "services/training/sync_outbox.py",
     'if digest != envelope["sha256"]:', "if False:",
     "tests/unit/test_hpc_migration_outbox.py"),
    ("public-registry", "services/training/github_registry.py",
     'if info.get("private") is not True or info.get("full_name") != "anachroni-co/capibara-training-registry":',
     "if False:", "tests/unit/test_hpc_github_registry.py"),
    ("remote-content-conflict", "services/training/github_registry.py",
     "if raw != expected:", "if False:",
     "tests/unit/test_hpc_github_registry.py"),
    ("duplicate-owner", "services/training/artifact_catalog.py",
     "if row != expected:", "if False:",
     "tests/unit/test_hpc_local_database.py"),
    ("local-training", "training/hpc/compute_router.py",
     "(c.target != Target.LOCAL_CPU or task in CPU_TASKS)", "True",
     "tests/unit/test_hpc_compute_router.py"),
    ("requeue-parent", "training/hpc/remote/slurm_client.py",
     'fields.get("Requeue") != "0" or ', "",
     "tests/unit/test_hpc_recovery_dispatch.py"),
    ("accounting-disagreement", "training/hpc/remote/slurm_client.py",
     "if observed.state != state or observed.exit_code is None:", "if False:",
     "tests/unit/test_hpc_recovery_dispatch.py"),
    ("atomic-reservation", "services/training/atomic_journal.py",
     "self.registry.reserve_in_transaction(db, ident, gpu_minutes, budget)", "pass",
     "tests/unit/test_hpc_atomic_journal.py"),
    ("runtime-evidence-tampering", "services/training/runtime_evidence.py",
     'if digest(record)!=obj["sha256"]:', "if False:",
     "tests/unit/test_hpc_runtime_evidence.py"),
    ("snapshot-job-binding", "services/training/registry_versions.py",
     "if jobs.get(o.attempt)!=o.job_id:", "if False:",
     "tests/unit/test_hpc_registry_v2.py"),
    ("tpu-budget-limit", "training/hpc/providers/google_tpu.py",
     "if units > self.profile.max_chip_minutes:", "if False:",
     "tests/unit/test_hpc_google_tpu.py"),
    ("budget-estimate-limit", "services/training/budget_view.py",
     "requested<=remaining", "True",
     "tests/unit/test_hpc_budget_view.py"),
    ("nonterminal-accounting", "services/training/accounting_journal.py",
     "observed.state not in TERMINAL or ", "",
     "tests/unit/test_hpc_accounting_journal.py"),
    ("hpc-partition-identity", "services/training/hpc_profile_view.py",
     'p.partition in [line.strip().rstrip("*") for line in output.splitlines()]', "True",
     "tests/unit/test_hpc_profile_view.py"),
    ("stale-remote-cache", "services/training/remote_coordinator.py",
     "if cache and self.epoch==epoch and not self.writers:", "if cache:",
     "tests/unit/test_hpc_remote_coordinator.py"),
    ("unknown-tokenizer-comparison", "services/training/research_dashboard.py",
     "if None in datasets or None in tokenizers:", "if False:",
     "tests/unit/test_hpc_research_dashboard.py"),
    ("remote-shard-conflict", "services/training/dataset_transfer.py",
     "if result.split()[0:1]!=[expected]:", "if False:",
     "tests/unit/test_hpc_dataset_transfer.py"),
    ("handoff-reverification", "services/training/dataset_lifecycle.py",
     "receipt=self.transfer.stage(digest,verify_only=True)", 'receipt={"verified":True,"manifest_sha256":digest,"remote_manifest":row["destination"]}',
     "tests/unit/test_hpc_dataset_lifecycle.py"),
    ("managed-manifest-pin", "training/hpc/distributed_dataset.py",
     "if hashlib.sha256(payload).hexdigest() != manifest_sha256:", "if False:",
     "tests/unit/test_hpc_managed_datasets.py"),
    ("worker-receipt-required", "services/training/dataset_queue.py",
     "if not valid:", "if False:",
     "tests/unit/test_hpc_dataset_queue.py"),
    ("cleanup-remote-verification", "services/training/dataset_cleanup.py",
     "self._verify_remote(digest,row,entries)", "pass",
     "tests/unit/test_hpc_dataset_cleanup.py"),
    ("cpu-uncertain-block", "services/training/cpu_queue.py",
     "SELECT 1 FROM cpu_tasks WHERE state IN ('RUNNING','UNCERTAIN')", "SELECT 1 FROM cpu_tasks WHERE state='RUNNING'",
     "tests/unit/test_hpc_cpu_queue.py::test_failure_blocks_reexecution"),
    ("offline-transport-guard", "services/training/connectivity.py",
     "if not self.enabled():", "if False:",
     "tests/unit/test_hpc_connectivity.py"),
]


def run_tests(root, test, report):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(root))
    result = subprocess.run([sys.executable,"-m","pytest","-q",test,
                             "--junitxml="+str(report)],
                            cwd=root,env=env,capture_output=True,text=True,timeout=90)
    if not report.exists():
        print(result.stdout[-4000:], result.stderr[-4000:], flush=True)
        return "error"
    xml = ET.parse(report)
    cases = xml.findall(".//testcase")
    if result.returncode == 0 and cases and any(c.find("skipped") is None for c in cases):
        return "passed"
    if result.returncode == 1 and any(c.find("failure") is not None for c in cases) and not any(c.find("error") is not None for c in cases):
        return "failed"
    print(result.stdout[-4000:], result.stderr[-4000:], flush=True)
    return "error"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mutant", action="append", choices=[m[0] for m in MUTANTS],
                        help="Run selected named mutants; default runs all")
    args = parser.parse_args()
    selected = [m for m in MUTANTS if not args.mutant or m[0] in args.mutant]
    results = []
    with tempfile.TemporaryDirectory(prefix="capibara-mutation-") as tmp:
        tmp = Path(tmp)
        work = tmp/"source"
        # CI checkout only; ignore caches, VCS and local credentials.
        work.mkdir()
        for directory in ("services","training","tests","config"):
            shutil.copytree(ROOT/directory,work/directory,
                            ignore=shutil.ignore_patterns("__pycache__",".pytest_cache",".git",".env*"))
        for name,path,old,new,test in selected:
            source = work/path
            original = source.read_text()
            report = tmp/"junit.xml"
            report.unlink(missing_ok=True)
            try:
                baseline = run_tests(work,test,report)
                matches = original.count(old)
                if baseline != "passed" or matches != 1:
                    print(f"{name}: baseline={baseline}, anchor_matches={matches}, test={test}", flush=True)
                    status = "error"
                else:
                    source.write_text(original.replace(old,new,1))
                    report.unlink(missing_ok=True)
                    result = run_tests(work,test,report)
                    status = {"failed":"killed","passed":"survived","error":"error"}[result]
            except (subprocess.TimeoutExpired,ET.ParseError) as exc:
                print(f"{name}: {type(exc).__name__}", flush=True)
                status = "error"
            finally:
                source.write_text(original)
            results.append({"mutant":name,"status":status})
            print(name,status,flush=True)
    killed = sum(r["status"]=="killed" for r in results)
    print(json.dumps({"killed":killed,"total":len(results),"results":results}))
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

"""Read-only deployment profile and bounded remote preflight."""
from dataclasses import asdict
import re
import subprocess
import json
from pathlib import PurePosixPath

_IDENTIFIER=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


def parse_associations(raw,user):
    if len(raw)>262144:
        raise ValueError('Association response too large')
    rows=[]
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields=line.split('|')
        if len(fields)!=5:
            raise ValueError('Unexpected association format')
        cluster,owner,account,partition,qos=fields
        if owner!=user:
            continue
        names=qos.split(',') if qos else []
        if not all(_IDENTIFIER.fullmatch(x) for x in [cluster,account,*names]) or (partition and not _IDENTIFIER.fullmatch(partition)):
            raise ValueError('Unexpected association identifiers')
        row={'cluster':cluster,'account':account,'partition':partition or None,'qos':names}
        if row not in rows:
            rows.append(row)
        if len(rows)>500:
            raise ValueError('Too many associations')
    return rows


_SOFTWARE_FAMILIES = {"cuda", "cudnn", "nccl", "python", "anaconda", "miniforge",
                      "singularity", "apptainer", "jax", "colabfold", "nvidia-hpc-sdk", "openmpi", "ucx",
                      "mkl", "hdf5"}
_MODULE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9][A-Za-z0-9_.+-]*)+")


def parse_software_modules(raw):
    if len(raw) > 262144:
        raise ValueError("Module response too large")
    modules = {}
    for token in raw.split():
        if not _MODULE.fullmatch(token):
            continue
        family = token.split("/", 1)[0].lower()
        if family in _SOFTWARE_FAMILIES:
            modules.setdefault(family, set()).add(token)
    if sum(map(len, modules.values())) > 500:
        raise ValueError("Too many modules")
    return {family: sorted(names) for family, names in sorted(modules.items())}


def valid_module_name(name):
    """Only explicit versioned inventory families, never shell fragments or paths."""
    return (isinstance(name, str) and len(name) <= 128 and
            _MODULE.fullmatch(name) is not None and
            name.split("/", 1)[0].lower() in _SOFTWARE_FAMILIES)


_REQUIREMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*(?:/[A-Za-z0-9][A-Za-z0-9_.+-]*)*")
_DECLARATION = re.compile(r'^\s*(prereq|depends_on|conflict|family)\s*\((.*)\)\s*$')
_LITERAL = re.compile(r'\s*"([^"]+)"\s*')


def parse_module_details(raw, name):
    """Extract literal Lmod Lua declarations, not executable modulefile code.

    This is observed metadata only, never proof that the module can load.
    """
    if not valid_module_name(name) or len(raw) > 262144:
        raise ValueError("Invalid module response")
    # Require the selected module's Lmod Lua header, not a banner or Tcl output.
    header = re.compile(r"^\s*/[^\s]+/" + re.escape(name) + r"\.lua:\s*$")
    lines = raw.splitlines()
    if not any(header.fullmatch(line) for line in lines):
        raise ValueError("Module metadata unavailable")
    fields = {key: set() for key in ("prereq", "depends_on", "conflict", "family")}
    review = False
    for line in lines:
        match = _DECLARATION.fullmatch(line)
        if match:
            key, args = match.groups()
            values = [_LITERAL.fullmatch(arg) for arg in args.split(",")]
            if not all(values):
                review = True
                continue
            names = [value.group(1) for value in values]
            if any(len(n) > 128 or not _REQUIREMENT.fullmatch(n) for n in names):
                review = True
                continue
            fields[key].update(names)
        elif line.lstrip().startswith(("if ", "if(", "else", "for ", "while ")) or re.search(r"\b(?:prereq(?:_any)?|depends_on(?:_any)?|conflict|family|load|always_load|try_load|load_any|if)\s*\(", line):
            # Alternatives, dynamic declarations and load effects require manual review.
            review = True
    if sum(map(len, fields.values())) > 128:
        raise ValueError("Too many module declarations")
    return {"prerequisites": sorted(fields["prereq"]),
            "dependencies": sorted(fields["depends_on"]),
            "conflicts": sorted(fields["conflict"]),
            "families": sorted(fields["family"]),
            "manual_review_required": review}


def valid_module_selection(names):
    return (isinstance(names, list) and 1 <= len(names) <= 8 and
            all(valid_module_name(name) for name in names) and len(set(names)) == len(names))


def module_load_preview(details):
    """Plan only against explicitly selected, observed versions.

    A family-only dependency matches one chosen version; never infer a default.
    Conflicts with the module itself are normal Lmod declarations.
    """
    names = sorted(details)
    issues = []
    edges = {name: set() for name in names}

    def matches(requirement, candidate):
        return requirement == candidate or ("/" not in requirement and
            candidate.split("/", 1)[0].lower() == requirement.lower())

    for name in names:
        metadata = details[name]
        same_family = [other for other in names if other != name and
                       other.split("/", 1)[0].lower() == name.split("/", 1)[0].lower()]
        for other in same_family:
            issues.append({"kind": "multiple_versions", "module": name, "related": other})
        if metadata["manual_review_required"]:
            issues.append({"kind": "manual_review", "module": name})
        for requirement in sorted(set(metadata["prerequisites"] + metadata["dependencies"])):
            candidates = [other for other in names if matches(requirement, other)]
            if len(candidates) != 1:
                issues.append({"kind": "missing" if not candidates else "ambiguous",
                               "module": name, "related": requirement})
            else:
                edges[name].add(candidates[0])
        for other in names:
            if other == name:
                continue
            if (any(matches(conflict, other) for conflict in metadata["conflicts"]) or
                    set(metadata["families"]) & set(details[other]["families"])):
                issues.append({"kind": "conflict", "module": name, "related": other})

    order = []
    remaining = set(names)
    while remaining:
        ready = sorted(name for name in remaining if not edges[name] & remaining)
        if not ready:
            issues.append({"kind": "cycle", "module": sorted(remaining)[0]})
            break
        order.extend(ready)
        remaining.difference_update(ready)
    return {"status": "blocked" if issues else "preview",
            "order": [] if issues else order, "issues": issues}


_MODULE_MARKER = "__CAPIBARA_MODULE_DETAIL__ "


def parse_module_batch(raw, names):
    if len(raw) > 262144:
        raise ValueError("Module response too large")
    sections = {}
    current = None
    for line in raw.splitlines():
        if line.startswith(_MODULE_MARKER):
            current = line[len(_MODULE_MARKER):]
            if current not in names or current in sections:
                raise ValueError("Unexpected module section")
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    if set(sections) != set(names):
        raise ValueError("Incomplete module metadata")
    return {name: parse_module_details("\n".join(sections[name]), name) for name in names}


# Candidate follows the versions exercised by the CPU JAX CI; CUDA wheels
# and a real H100 training run still require independent validation.
_CANDIDATE_PACKAGES = {
    "jax": "0.4.38", "jaxlib": "0.4.38", "flax": "0.10.2", "optax": "0.2.4",
    "orbax-checkpoint": "0.11.5", "numpy": "1.26.4",
    "jax-cuda12-plugin": "0.4.38", "jax-cuda12-pjrt": "0.4.38",
}
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!_-]{0,79}")
_RUNTIME_PROBE = """import importlib.metadata as m, json, platform
names = %r
packages = {}
for name in names:
    try:
        packages[name] = m.version(name)
    except m.PackageNotFoundError:
        packages[name] = None
print(json.dumps({"python": platform.python_version(), "packages": packages}))
""" % list(_CANDIDATE_PACKAGES)


def parse_runtime_inventory(raw):
    if len(raw) > 16384:
        raise ValueError("Runtime inventory too large")
    result = json.loads(raw)
    if not isinstance(result, dict) or set(result) != {"python", "packages"}:
        raise ValueError("Unexpected runtime inventory")
    version, packages = result["python"], result["packages"]
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,3}", version):
        raise ValueError("Unexpected Python version")
    if not isinstance(packages, dict) or set(packages) != set(_CANDIDATE_PACKAGES):
        raise ValueError("Unexpected package inventory")
    if any(value is not None and (not isinstance(value, str) or not _VERSION.fullmatch(value))
           for value in packages.values()):
        raise ValueError("Unexpected package version")
    checks = [{"package": name, "expected": expected, "observed": packages[name],
               "status": "missing" if packages[name] is None else
                         "matches" if packages[name] == expected else "mismatch"}
              for name, expected in _CANDIDATE_PACKAGES.items()]
    python_matches = version.startswith("3.11.")
    return {"python": version, "python_matches": python_matches, "packages": checks,
            "status": "matches_candidate" if python_matches and all(c["status"] == "matches" for c in checks) else "blocked"}


class HPCProfileView:
    def __init__(self,profile,transport,datasets, *, transfer_transport=None, transfer_root=None):
        self.profile=profile
        self.transport=transport
        self.datasets=dict(datasets)
        self.transfer_transport = transfer_transport
        self.transfer_root = transfer_root

    def describe(self):
        return {"provider":"marenostrum5","ssh_alias":self.transport.host_alias,
                "cluster":asdict(self.profile),"dataset_ids":sorted(self.datasets),
                "editable":False,"credentials":"system_openssh"}

    def preflight(self):
        p=self.profile
        # Fixed commands, paths from trusted deployment only. No mkdir/sbatch.
        checks=[
            ("scheduler_tools",["sh","-c","command -v sbatch >/dev/null && command -v squeue >/dev/null && command -v sacct >/dev/null && command -v sinfo >/dev/null"]),
            ("partition_visible",["sinfo","--noheader","--partition",p.partition,"--format=%P"]),
            ("deployment_paths",["sh","-c",'test -d "$1" && test -r "$1/scripts/slurm/train_marenostrum5.sh" && test -x "$2" && test -d "$3" && test -w "$3"',"sh",p.repository,p.python,p.experiment_root]),
        ]
        results=[]
        for name,args in checks:
            try:
                output=self.transport.run(args)
                ok=name!="partition_visible" or p.partition in [line.strip().rstrip("*") for line in output.splitlines()]
                results.append({"check":name,"status":"passed" if ok else "failed"})
            except Exception:
                results.append({"check":name,"status":"unavailable"})
        return {"checks":results,"ready_for_review":all(r["status"]=="passed" for r in results),
                "submission_authorized":False,"account_qos_verified":False,
                "dataset_contents_verified":False}

    def software(self):
        """Inventory only: no module load, installation or compute allocation."""
        result = {"status": "unavailable", "modules": {}, "runtime_verified": False,
                  "profile_modified": False, "submission_authorized": False}
        try:
            # Lmod and Environment Modules commonly emit inventory on stderr.
            raw = self.transport.run(["bash", "-lc",
                "LC_ALL=C TERM=dumb module -t avail 2>&1"])
            result["modules"] = parse_software_modules(raw)
            result["status"] = "passed" if result["modules"] else "no_matching_modules"
        except subprocess.TimeoutExpired:
            result["reason"] = "ssh_timeout"
        except subprocess.CalledProcessError:
            result["reason"] = "remote_command_failed"
        except Exception:
            result["reason"] = "inventory_unavailable"
        return result


    def inspect_module(self, name):
        """Inspect one explicitly selected module; no load or environment mutation."""
        if not valid_module_name(name):
            raise ValueError("Invalid module name")
        result = {"module": name, "status": "unavailable", "prerequisites": [],
                  "dependencies": [], "conflicts": [], "families": [],
                  "manual_review_required": True, "runtime_verified": False,
                  "profile_modified": False, "submission_authorized": False}
        try:
            raw = self.transport.run(["bash", "-lc",
                'LC_ALL=C TERM=dumb module show "$1" 2>&1', "studio-module", name])
            result.update(parse_module_details(raw, name))
            result["status"] = "passed"
        except subprocess.TimeoutExpired:
            result["reason"] = "ssh_timeout"
        except subprocess.CalledProcessError:
            result["reason"] = "remote_command_failed"
        except Exception:
            result["reason"] = "metadata_unavailable"
        return result


    def preview_modules(self, names):
        if not valid_module_selection(names):
            raise ValueError("Invalid module selection")
        result = {"status": "unavailable", "order": [], "issues": [],
                  "runtime_verified": False, "profile_modified": False,
                  "submission_authorized": False}
        try:
            # One bounded SSH command; names are positional arguments, never script text.
            raw = self.transport.run(["bash", "-lc",
                'export LC_ALL=C TERM=dumb; for name in "$@"; do '
                'printf "\\n__CAPIBARA_MODULE_DETAIL__ %s\\n" "$name"; '
                'module show "$name" 2>&1 || exit 1; done',
                "studio-module-preview", *names])
            result.update(module_load_preview(parse_module_batch(raw, names)))
        except subprocess.TimeoutExpired:
            result["reason"] = "ssh_timeout"
        except subprocess.CalledProcessError:
            result["reason"] = "remote_command_failed"
        except Exception:
            result["reason"] = "metadata_unavailable"
        return result


    def transfer_diagnostics(self):
        """Read-only check of the administratively configured transfer endpoint."""
        transport = self.transfer_transport
        result = {"status": "unavailable", "transfer_alias": None, "identity": None,
                  "checks": {}, "quota_verified": False, "transfer_authorized": False,
                  "profile_modified": False}
        if transport is None or transport.host_alias == self.transport.host_alias:
            result["reason"] = "dedicated_alias_not_configured"
            return result
        result["transfer_alias"] = transport.host_alias
        root = self.transfer_root
        try:
            user = transport.run(["id", "-un"]).strip()
            if not _IDENTIFIER.fullmatch(user):
                raise ValueError("Invalid identity")
            result["identity"] = user
            result["checks"]["identity"] = "passed"
        except Exception:
            result["checks"]["identity"] = "unavailable"
            return result
        if not isinstance(root, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", root) or ".." in PurePosixPath(root).parts:
            result["checks"]["approved_dataset_root"] = "not_configured"
            result["status"] = "partial"
            return result
        root = root.rstrip("/")
        try:
            # Never create a directory or test file; reject noncanonical paths and
            # symlink traversal. The result is a permission observation, not quota.
            response = transport.run(["sh", "-c",
                'canonical=$(realpath -e -- "$1") && test "$canonical" = "$1" '
                '&& test -d "$1" && test -r "$1" && test -w "$1" && test -x "$1" '
                '&& printf passed', "studio-transfer", root]).strip()
            result["checks"]["approved_dataset_root"] = "passed" if response == "passed" else "unavailable"
        except Exception:
            result["checks"]["approved_dataset_root"] = "unavailable"
        result["status"] = "partial"
        return result


    def runtime_inventory(self):
        """Inspect the configured Python executable without importing JAX or installing anything."""
        result = {"status": "unavailable", "python": None, "python_matches": False,
                  "packages": [], "candidate": "jax-cuda12-python311",
                  "runtime_verified": False, "imports_verified": False,
                  "gpu_verified": False, "submission_authorized": False,
                  "profile_modified": False}
        try:
            # The executable comes solely from the trusted deployment profile.
            # Isolated mode ignores PYTHONHOME/PYTHONPATH, -B prevents pyc writes.
            raw = self.transport.run([self.profile.python, "-I", "-B", "-c", _RUNTIME_PROBE])
            result.update(parse_runtime_inventory(raw))
        except subprocess.TimeoutExpired:
            result["reason"] = "ssh_timeout"
        except subprocess.CalledProcessError:
            result["reason"] = "configured_python_unavailable"
        except Exception:
            result["reason"] = "inventory_unavailable"
        return result

    def discover(self):
        """Read scheduler association evidence; never infer allocation permission."""
        result={"ssh_alias":self.transport.host_alias,"user":None,"associations":[],
                "visible_partitions":[],"checks":{},"submission_authorized":False,
                "project_scope_verified":False,"allocation_balance_verified":False,
                "profile_modified":False}
        try:
            user=self.transport.run(["id","-un"]).strip()
            if not _IDENTIFIER.fullmatch(user):
                raise ValueError("Invalid remote identity")
            result["user"]=user
            result["checks"]["identity"]="passed"
        except Exception:
            result["checks"]["identity"]="unavailable"
            return result
        try:
            raw=self.transport.run(["sacctmgr","--noheader","--parsable2","show","assoc",
                "where","user="+user,"format=Cluster,User,Account,Partition,QOS"])
            result["associations"]=parse_associations(raw,user)
            result["checks"]["associations"]="passed"
        except Exception:
            result["checks"]["associations"]="unavailable"
        try:
            raw=self.transport.run(["sinfo","--noheader","--format=%P"])
            if len(raw)>262144:
                raise ValueError("Partition response too large")
            names=sorted({line.strip().rstrip("*") for line in raw.splitlines() if line.strip()})
            if len(names)>500 or not all(_IDENTIFIER.fullmatch(x) for x in names):
                raise ValueError("Invalid partition response")
            result["visible_partitions"]=names
            result["checks"]["partitions"]="passed"
        except Exception:
            result["checks"]["partitions"]="unavailable"
        return result

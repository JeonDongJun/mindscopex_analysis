"""Recover derived CPU analysis, never remote execution or original failed state.

The default is a read-only proposal. Only --apply invokes the fixed Linux CPU
interpreter. A recovered report remains explicitly separate from native success.
This module deliberately has no torch or model imports: report rendering is CPU
metadata verification, not another scientific audit execution.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
CPU_PYTHON = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python")
STATE_PATH = "results/analysis/greedy_20261006/state.json"
NATIVE_STATE = Path("/home/jdj98/mindscopex_supervision/greedy_20261006/state.json")
REGISTRY_PATH = "results/analysis/greedy_20261006/cpu_audit_recovered_runs.json"
RECEIPT_NAME = "CPUaudit_recovery.json"
ROOT_OWNED_DERIVED_NAMES = frozenset(
    f"research_20261006_greedy_l55_fixed_direction_transfer_{kind}"
    for kind in ("relation", "role", "premise")
)
AUDITORS = {
    "fixed_direction_type_transfer": (
        "scripts/append_greedy_fixed_direction_type_transfer_20261006.py"
    ),
    "sae_cached_type_preflight": "scripts/append_greedy_cached_type_preflight_20261006.py",
    "sae_cached_type_causal": "scripts/append_greedy_cached_type_causal_20261006.py",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
PROVENANCE_CODE = (
    "import json,sys,platform,torch;"
    "print(json.dumps({'platform':sys.platform,'python_executable':sys.executable,"
    "'torch_version':torch.__version__,'torch_cuda_build':torch.version.cuda,"
    "'cuda_visible_devices':__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),"
    "'device':'cpu','machine':platform.machine()}))"
)


class RecoveryError(ValueError):
    """Only fixed reason codes are exposed by the CLI."""


def require(condition, reason):
    if not condition:
        raise RecoveryError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def object_json(path):
    value = json.loads(Path(path).read_bytes())
    require(type(value) is dict, "json_object_required")
    return value


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def repo_path(value, root):
    """Map only this repository's exact Windows/WSL prefixes, not arbitrary paths."""
    root = Path(root).resolve()
    text = str(value).replace("\\", "/")
    for prefix in ("/mnt/d/dev/colab/", "D:/dev/colab/", "d:/dev/colab/"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    path = Path(text)
    result = (path if path.is_absolute() else root / path).resolve()
    require(result.is_relative_to(root), "outside_repository")
    return result


def run_path(value, root):
    path = repo_path(value, root)
    require(path.parent == Path(root).resolve() / "results/runs", "outside_runs_directory")
    require(path.is_dir() and SAFE_NAME.fullmatch(path.name), "existing_run_required")
    return path


def state_location(value, root):
    text = str(value or STATE_PATH)
    if text == str(NATIVE_STATE):
        path = Path(text)
        require(path.resolve() == NATIVE_STATE, "native_state_symlink_not_authorized")
        return path
    path = repo_path(text, root)
    require(path == Path(root) / STATE_PATH, "state_location_not_authorized")
    return path


def file_proof(path):
    path = Path(path)
    data = path.read_bytes()
    return {"sha256": digest(data), "size_bytes": len(data)}


def safe_member(name):
    value = PurePosixPath(name)
    require(
        type(name) is str
        and name
        and not value.is_absolute()
        and ".." not in value.parts
        and "\\" not in name,
        "unsafe_archive_member",
    )


def full_evidence(run, root):
    """Validate unmodified completed execution and the full collected archive."""
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    name, job = config["run"]["name"], config["run"]["job"]
    require(type(name) is str and SAFE_NAME.fullmatch(name), "invalid_run_name")
    require(job in AUDITORS and run.name.endswith("_" + name), "unsupported_job_or_run")
    launcher = object_json(run / "launcher_manifest.json")
    payload = launcher.get("payload", {})
    require(type(payload) is dict, "invalid_launcher")
    require(payload.get("run_name") == name and payload.get("job") == job, "launcher_identity")
    require(payload.get("source") == "archive", "source_archive_required")
    expected_remote = payload.get("remote_output_root", "").rstrip("/") + "/" + name
    execution = object_json(run / "exec_status.json")
    receipt = object_json(run / "collection_receipt.json")
    status = object_json(run / "collection_status.json")
    require(
        type(execution.get("returncode")) is int
        and execution["returncode"] == 0
        and execution.get("failure_codes") == []
        and execution.get("done_marker_seen") is True,
        "original_execution_not_complete",
    )
    require(
        status.get("status") == "collected"
        and status.get("compute_status") == "validated_complete"
        and status.get("session") == launcher.get("session")
        and status.get("remote_run_dir") == expected_remote,
        "collection_status_not_complete",
    )
    require(
        receipt.get("scope") == "full"
        and receipt.get("remote_file_manifest_available") is True
        and receipt.get("not_collected_from_full_manifest") == [],
        "full_archive_required",
    )
    archive = run / "artifacts.zip"
    archive_proof = file_proof(archive)
    require(
        receipt.get("archive_sha256") == archive_proof["sha256"]
        and execution.get("archive_sha256") == archive_proof["sha256"]
        and type(receipt.get("archive_bytes")) is int
        and receipt["archive_bytes"] == archive_proof["size_bytes"],
        "archive_receipt_mismatch",
    )
    raw_files = {}
    with zipfile.ZipFile(archive) as bundle:
        names = [item.filename for item in bundle.infolist() if not item.is_dir()]
        require(
            len(names) == len(set(names)) and bundle.testzip() is None, "archive_crc_or_duplicates"
        )
        for member in names:
            safe_member(member)
        require("artifact_manifest.json" in names, "manifest_missing")
        manifest = json.loads(bundle.read("artifact_manifest.json"))
        require(type(manifest) is dict, "manifest_object_required")
        require(
            manifest.get("run_name") == name
            and manifest.get("job") == job
            and manifest.get("remote_run_dir") == expected_remote
            and type(manifest.get("job_returncode")) is int
            and manifest["job_returncode"] == 0,
            "remote_manifest_identity",
        )
        records = manifest.get("files")
        require(
            type(records) is list and all(type(x) is dict for x in records),
            "manifest_files_required",
        )
        named = {item.get("name"): item for item in records}
        require(
            len(named) == len(records) and set(named) == set(names) - {"artifact_manifest.json"},
            "full_manifest_members_mismatch",
        )
        for member in names:
            data = bundle.read(member)
            if member != "artifact_manifest.json":
                entry = named[member]
                require(
                    type(entry.get("size")) is int
                    and entry["size"] == len(data)
                    and entry.get("sha256") == digest(data),
                    "manifest_member_mismatch",
                )
            local = (run / "artifacts" / member).resolve()
            require(local.is_relative_to(run / "artifacts"), "artifact_symlink_escape")
            require(local.read_bytes() == data, "local_artifact_mismatch")
            raw_files[local.relative_to(root).as_posix()] = file_proof(local)
        log = bundle.read("job.log").decode("utf8")
        require(
            "JOB_FAILED" not in log and re.search(r"^DONE\b", log, re.MULTILINE),
            "remote_done_required",
        )
        snapshot = json.loads(bundle.read("config_snapshot.json"))
        require(typed_equal(snapshot, config), "snapshot_configuration_mismatch")
    config_path = repo_path(launcher["config"], root)
    require(config_path.parent == root / "experiments/configs", "submitted_config_location")
    require(
        config_path.read_bytes() == (run / "config.toml").read_bytes(), "submitted_config_changed"
    )
    with zipfile.ZipFile(run / "source.zip") as source:
        members = [item.filename for item in source.infolist() if not item.is_dir()]
        require(
            len(members) == len(set(members)) and source.testzip() is None, "source_zip_invalid"
        )
        for member in members:
            safe_member(member)
        relative = config_path.relative_to(root).as_posix()
        require(
            source.read(relative) == (run / "config.toml").read_bytes(), "source_config_mismatch"
        )
    for filename in (
        "config.toml",
        "source.zip",
        "artifacts.zip",
        "collection_receipt.json",
        "collection_status.json",
        "exec_status.json",
        "launcher_manifest.json",
    ):
        path = run / filename
        raw_files[path.relative_to(root).as_posix()] = file_proof(path)
    raw_files[config_path.relative_to(root).as_posix()] = file_proof(config_path)
    return {"run_name": name, "job": job, "raw_files": raw_files, "config": config}


def failed_source(state, name, run, root):
    require(type(state) is dict and type(state.get("jobs")) is dict, "original_state_required")
    entry = state["jobs"].get(name)
    require(type(entry) is dict and entry.get("status") == "failed", "original_job_not_failed")
    error = entry.get("error")
    require(
        type(error) is str and re.fullmatch(r"analysis returned -?[1-9][0-9]*", error),
        "not_analysis_failure",
    )
    require(run_path(entry.get("run_dir", ""), root) == run, "state_run_mismatch")
    require(
        repo_path(entry.get("config", ""), root).read_bytes() == (run / "config.toml").read_bytes(),
        "state_config_mismatch",
    )
    require(
        type(entry.get("fingerprint")) is str and HEX.fullmatch(entry["fingerprint"]),
        "state_fingerprint_missing",
    )
    log_path = Path(entry.get("log", ""))
    require(log_path.is_absolute() and log_path.is_file(), "original_failure_log_missing")
    history = entry.get("history")
    require(
        type(history) is list and history and type(history[-1]) is dict, "failure_history_missing"
    )
    require(
        history[-1].get("phase") == "analysis" and history[-1].get("log") == str(log_path),
        "failure_history_mismatch",
    )
    return {
        "status": "failed",
        "fingerprint": entry["fingerprint"],
        "error": error,
        "entry_sha256": digest(canonical(entry)),
        "analysis_failure_log": str(log_path),
        "analysis_failure_log_proof": file_proof(log_path),
    }


def module_file(module, root):
    if not module:
        return None
    parts = module.split(".")
    for base in (root, root / "src"):
        for path in (
            base.joinpath(*parts).with_suffix(".py"),
            base.joinpath(*parts) / "__init__.py",
        ):
            if path.is_file() and path.resolve().is_relative_to(root):
                return path.resolve()
    return None


def auditor_sources(job, root):
    """Freeze the local statically imported auditor/helper closure, not packages."""
    pending = [root / AUDITORS[job], root / "scripts/recover_cpu_audit_20261006.py"]
    visited = set()
    while pending:
        path = pending.pop().resolve()
        require(path.is_relative_to(root) and path.is_file(), "auditor_source_missing")
        if path in visited:
            continue
        visited.add(path)
        tree = ast.parse(path.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module
                if node.level:
                    base = root / "src" if path.is_relative_to(root / "src") else root
                    package = list(path.parent.relative_to(base).parts)
                    require(node.level <= len(package), "relative_helper_import_outside_repository")
                    package = package[: len(package) - node.level + 1]
                    module = ".".join([*package, *([module] if module else [])])
                names = [module] + [f"{module}.{alias.name}" for alias in node.names]
            for name in names:
                resolved = module_file(name, root)
                if resolved:
                    pending.append(resolved)
    return {path.relative_to(root).as_posix(): file_proof(path) for path in sorted(visited)}


def input_sources(config, root):
    proofs = {}

    def visit(value):
        if type(value) is dict:
            for item in value.values():
                visit(item)
        elif type(value) is list:
            for item in value:
                visit(item)
        elif type(value) is str and value.startswith(
            ("experiments/assets/", "src/mindscopex_analysis/data/")
        ):
            path = repo_path(value, root)
            require(path.is_file(), "consumed_input_missing")
            proofs[path.relative_to(root).as_posix()] = file_proof(path)

    visit(config)
    return proofs


def check_files(proofs, root):
    require(type(proofs) is dict and proofs, "file_proofs_required")
    for name, proof in proofs.items():
        require(type(name) is str and type(proof) is dict, "file_proof_schema")
        path = repo_path(name, root)
        require(path.relative_to(root).as_posix() == name, "noncanonical_file_path")
        require(typed_equal(file_proof(path), proof), "immutable_evidence_changed")


def default_runner(argv, *, cwd, env, timeout):
    return subprocess.run(argv, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True)


def execute_json(argv, root, runner):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    result = runner(argv, cwd=str(root), env=env, timeout=240)
    require(type(result.returncode) is int and result.returncode == 0, "cpu_command_failed")
    try:
        proof = json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        raise RecoveryError("cpu_command_json_required") from exc
    require(type(proof) is dict, "cpu_command_object_required")
    return proof


def audit_passed(proof, job):
    require(type(proof) is dict, "audit_proof_required")
    if job == "fixed_direction_type_transfer":
        require(
            proof.get("receipt_verified") is True and proof.get("technical_completed") is True,
            "original_audit_not_passed",
        )
    else:
        require(proof.get("technical_audit") == "passed", "original_audit_not_passed")


def validate_cpu_provenance(provenance):
    require(
        type(provenance) is dict
        and provenance.get("platform") == "linux"
        and provenance.get("device") == "cpu"
        and provenance.get("python_executable") == str(CPU_PYTHON)
        and provenance.get("cuda_visible_devices") == ""
        and type(provenance.get("torch_version")) is str
        and re.fullmatch(r"2\.11\.[0-9]+(?:\+cpu)?", provenance["torch_version"])
        and provenance.get("torch_cuda_build") is None,
        "fixed_linux_cpu_provenance_required",
    )


def atomic_create(path, data):
    require(not path.exists(), "immutable_output_already_exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise RecoveryError("output_creation_race") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def register_receipt(path, record):
    """Cooperating writers lock, then exact-byte CAS; existing entries never change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RecoveryError("registry_locked") from exc
    try:
        os.close(descriptor)
        before = path.read_bytes() if path.exists() else None
        registry = json.loads(before) if before is not None else {"schema_version": 1, "runs": []}
        require(
            type(registry) is dict
            and type(registry.get("schema_version")) is int
            and registry["schema_version"] == 1
            and type(registry.get("runs")) is list,
            "registry_schema",
        )
        entries = registry["runs"]
        ids = [entry.get("run_name") for entry in entries if type(entry) is dict]
        require(
            len(ids) == len(entries) and len(ids) == len(set(ids)), "registry_duplicate_or_invalid"
        )
        existing = [entry for entry in entries if entry["run_name"] == record["run_name"]]
        if existing:
            require(typed_equal(existing[0], record), "registry_immutable_entry_changed")
            return
        new = {**registry, "runs": [*entries, record]}
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(canonical(new) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            require((path.read_bytes() if path.exists() else None) == before, "registry_cas_failed")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    finally:
        lock.unlink()


def recover_cpu_audit(
    run_dir,
    *,
    root=ROOT,
    state_path=None,
    registry_path=None,
    apply=False,
    runner=None,
):
    root = Path(root).resolve()
    run = run_path(run_dir, root)
    state_path = state_location(state_path, root)
    registry_path = repo_path(registry_path or REGISTRY_PATH, root)
    require(registry_path == root / REGISTRY_PATH, "registry_location_not_authorized")
    source = full_evidence(run, root)
    state = object_json(state_path)
    original = failed_source(state, source["run_name"], run, root)
    sources = auditor_sources(source["job"], root)
    inputs = input_sources(source["config"], root)
    receipt_path = run / RECEIPT_NAME
    plan = {
        "run_name": source["run_name"],
        "job": source["job"],
        "status": "read_only_cpu_audit_recovery_proposal",
        "original_status": "failed",
        "cpu_interpreter": str(CPU_PYTHON),
        "subprocess_executed": False,
        "model_reexecuted": False,
        "state_modified": False,
    }
    if not apply:
        return plan
    require(type(apply) is bool, "apply_boolean_required")
    analysis_path = run / "analysis.json"
    previous_analysis = None
    if analysis_path.exists():
        require(
            source["run_name"] in ROOT_OWNED_DERIVED_NAMES
            and source["job"] == "fixed_direction_type_transfer",
            "existing_analysis_not_overwritten",
        )
        existing = object_json(analysis_path)
        require(
            existing.get("run_name") == source["run_name"] and existing.get("job") == source["job"],
            "existing_analysis_identity_mismatch",
        )
        previous_analysis = file_proof(analysis_path)
    require(not receipt_path.exists(), "existing_recovery_not_overwritten")
    execute = runner or default_runner
    provenance = execute_json([str(CPU_PYTHON), "-c", PROVENANCE_CODE], root, execute)
    validate_cpu_provenance(provenance)
    auditor = root / AUDITORS[source["job"]]
    proof = execute_json([str(CPU_PYTHON), str(auditor), "--audit-run", str(run)], root, execute)
    audit_passed(proof, source["job"])
    require(
        proof.get("archive_sha256")
        == source["raw_files"][(run / "artifacts.zip").relative_to(root).as_posix()]["sha256"],
        "audit_archive_mismatch",
    )
    for files in (source["raw_files"], sources, inputs):
        if files:
            check_files(files, root)
    require(
        typed_equal(
            failed_source(object_json(state_path), source["run_name"], run, root), original
        ),
        "original_failure_changed",
    )
    execute_json([str(CPU_PYTHON), str(auditor), "--analyze-run", str(run)], root, execute)
    analysis = object_json(analysis_path)
    require(
        analysis.get("run_name") == source["run_name"] and analysis.get("job") == source["job"],
        "analysis_identity_mismatch",
    )
    for files in (source["raw_files"], sources, inputs):
        if files:
            check_files(files, root)
    require(
        typed_equal(
            failed_source(object_json(state_path), source["run_name"], run, root), original
        ),
        "original_failure_changed",
    )
    analysis_after = file_proof(analysis_path)
    if previous_analysis is not None:
        require(
            typed_equal(previous_analysis, analysis_after),
            "existing_derived_analysis_changed_raw_preserved",
        )
    receipt = {
        "schema_version": 1,
        "status": "verified_cpu_audit_recovery",
        "recovery_kind": "cpu_audit_recovery",
        "run_name": source["run_name"],
        "run_dir": run.relative_to(root).as_posix(),
        "job": source["job"],
        "original_failure": original,
        "original_state_path": (
            state_path.relative_to(root).as_posix()
            if state_path.is_relative_to(root)
            else str(NATIVE_STATE)
        ),
        "raw_files_before": source["raw_files"],
        "raw_files_after": source["raw_files"],
        "auditor_sources": sources,
        "consumed_inputs": inputs,
        "cpu_provenance": provenance,
        "audit_proof": proof,
        "audit_returncode": 0,
        "analyze_returncode": 0,
        "analysis_proof": analysis_after,
        "derived_analysis_before": previous_analysis,
        "derived_analysis_after": analysis_after,
        "existing_derived_analysis_recomputation_authorized": previous_analysis is not None,
        "existing_derived_analysis_byte_identical": previous_analysis is not None,
        "model_reexecuted": False,
        "remote_execution_modified": False,
        "original_failed_state_modified": False,
        "numerical_criteria_modified": False,
    }
    atomic_create(receipt_path, canonical(receipt) + b"\n")
    record = {
        "run_name": source["run_name"],
        "job": source["job"],
        "run_dir": run.relative_to(root).as_posix(),
        "receipt_path": receipt_path.relative_to(root).as_posix(),
        "receipt_proof": file_proof(receipt_path),
        "analysis_proof": file_proof(analysis_path),
    }
    register_receipt(registry_path, record)
    return {**plan, "status": "verified_cpu_audit_recovery", "subprocess_executed": True}


def verify_registry_record(record, *, root, state=None):
    require(type(record) is dict, "registry_record_required")
    run = run_path(record["run_dir"], root)
    receipt_path = repo_path(record["receipt_path"], root)
    require(receipt_path == run / RECEIPT_NAME, "receipt_location_mismatch")
    require(typed_equal(file_proof(receipt_path), record["receipt_proof"]), "receipt_changed")
    receipt = object_json(receipt_path)
    require(
        type(receipt.get("schema_version")) is int
        and receipt["schema_version"] == 1
        and receipt.get("status") == "verified_cpu_audit_recovery"
        and receipt.get("recovery_kind") == "cpu_audit_recovery"
        and receipt.get("run_name") == record.get("run_name")
        and receipt.get("job") == record.get("job")
        and receipt["job"] in AUDITORS
        and receipt.get("run_dir") == record.get("run_dir"),
        "recovery_receipt_identity",
    )
    for key in (
        "model_reexecuted",
        "remote_execution_modified",
        "original_failed_state_modified",
        "numerical_criteria_modified",
    ):
        require(receipt.get(key) is False, "recovery_not_cpu_only")
    for key in ("audit_returncode", "analyze_returncode"):
        require(type(receipt.get(key)) is int and receipt[key] == 0, "recovery_command_not_success")
    audit_passed(receipt["audit_proof"], receipt["job"])
    validate_cpu_provenance(receipt.get("cpu_provenance"))
    require(
        typed_equal(receipt.get("raw_files_before"), receipt.get("raw_files_after")),
        "recovery_raw_changes",
    )
    for files in (
        receipt["raw_files_before"],
        receipt["auditor_sources"],
        receipt["consumed_inputs"],
    ):
        if files:
            check_files(files, root)
    require(
        typed_equal(auditor_sources(receipt["job"], root), receipt["auditor_sources"]),
        "auditor_closure_changed",
    )
    require(
        typed_equal(file_proof(run / "analysis.json"), record["analysis_proof"])
        and typed_equal(record["analysis_proof"], receipt["analysis_proof"]),
        "analysis_changed",
    )
    require(
        typed_equal(receipt.get("derived_analysis_after"), receipt["analysis_proof"]),
        "derived_analysis_after_mismatch",
    )
    before = receipt.get("derived_analysis_before")
    if before is None:
        require(
            receipt.get("existing_derived_analysis_recomputation_authorized") is False
            and receipt.get("existing_derived_analysis_byte_identical") is False,
            "unauthorized_derived_analysis_proof",
        )
    else:
        require(
            receipt["run_name"] in ROOT_OWNED_DERIVED_NAMES
            and receipt["job"] == "fixed_direction_type_transfer"
            and receipt.get("existing_derived_analysis_recomputation_authorized") is True
            and receipt.get("existing_derived_analysis_byte_identical") is True
            and typed_equal(before, receipt["analysis_proof"]),
            "existing_derived_analysis_proof_mismatch",
        )
    original_state = (
        state
        if state is not None
        else object_json(state_location(receipt["original_state_path"], root))
    )
    require(
        typed_equal(
            failed_source(original_state, receipt["run_name"], run, root),
            receipt["original_failure"],
        ),
        "original_failure_changed",
    )
    full = full_evidence(run, root)
    require(
        typed_equal(full["raw_files"], receipt["raw_files_before"]), "full_proof_inventory_changed"
    )
    require(
        typed_equal(input_sources(full["config"], root), receipt["consumed_inputs"]),
        "consumed_input_inventory_changed",
    )
    archive_key = (run / "artifacts.zip").relative_to(root).as_posix()
    require(
        receipt["audit_proof"].get("archive_sha256") == full["raw_files"][archive_key]["sha256"],
        "audit_archive_mismatch",
    )
    analysis = object_json(run / "analysis.json")
    require(
        analysis.get("run_name") == receipt["run_name"] and analysis.get("job") == receipt["job"],
        "analysis_identity_mismatch",
    )
    return analysis, receipt


def merge_verified_cpu_audit_recoveries(index, registry, *, root=ROOT, state=None):
    """Hash-verify CPU recoveries; never execute auditors or alter native counts."""
    root = Path(root).resolve()
    merged = copy.deepcopy(index)
    require(type(merged) is dict and type(merged.get("runs", [])) is list, "index_schema")
    merged.setdefault("runs", [])
    try:
        path = repo_path(registry, root)
        require(path == root / REGISTRY_PATH, "registry_location_not_authorized")
        data = object_json(path)
        require(
            type(data.get("schema_version")) is int
            and data["schema_version"] == 1
            and type(data.get("runs")) is list,
            "registry_schema",
        )
        rows = data["runs"]
        names = [row.get("run_name") for row in rows if type(row) is dict]
        require(len(names) == len(rows) and len(names) == len(set(names)), "registry_duplicates")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return merged
    seen = {row.get("run_name") for row in merged["runs"] if type(row) is dict}
    for row in rows:
        if row["run_name"] in seen:
            continue
        try:
            analysis, receipt = verify_registry_record(row, root=root, state=state)
            analysis["cpu_audit_recovery"] = {
                "status": receipt["status"],
                "original_status": "failed",
                "original_fingerprint": receipt["original_failure"]["fingerprint"],
                "cpu_provenance": receipt["cpu_provenance"],
                "receipt_sha256": row["receipt_proof"]["sha256"],
                "original_state_modified": False,
                "model_reexecuted": False,
            }
            merged["runs"].append(analysis)
            seen.add(row["run_name"])
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
            continue
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        result = recover_cpu_audit(
            args.run_dir, state_path=args.state, registry_path=args.registry, apply=args.apply
        )
    except Exception as exc:
        reason = str(exc) if isinstance(exc, RecoveryError) else "invalid_or_unavailable_evidence"
        result = {"status": "refused", "reason_code": reason}
        if reason == "existing_derived_analysis_changed_raw_preserved":
            result["raw_evidence_unchanged"] = True
        print(json.dumps(result))
        raise SystemExit(1) from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

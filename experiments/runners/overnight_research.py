"""Run a finite, resumable research queue on up to three owned Colab sessions.

Queue JSON example::

    {"deadline": "2026-10-05T08:00:00+09:00",
     "session_prefix": "overnight-1004",
     "sessions": ["overnight-1004-a", "overnight-1004-b"],
     "jobs": [{"id": "screen", "config": "experiments/configs/screen.toml",
               "timeout_seconds": 1800,
               "analysis": [{"argv": ["{python}", "scripts/analyze.py",
                                       "{run_dir}"], "timeout_seconds": 120}]}]}

Dependencies use ``depends_on``. Conditional follow-ups additionally use ``when``:
``{"job": "screen", "relative_path": "analysis.json", "json_key": "rescues",
"op": ">=", "value": 1}``. JSON keys use dotted dictionary paths. The queue may
be extended atomically while running; existing job definitions must stay unchanged.
The supervisor never adopts an existing, unowned session or repeats successful jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TERMINAL = {"succeeded", "failed", "skipped_condition", "blocked_dependency", "skipped_deadline"}
OPERATORS = {"==", "!=", ">", ">=", "<", "<="}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
ALLOCATION_CAPACITY_RE = re.compile(
    r"quota or entitlement for this accelerator|too many (?:active )?sessions|"
    r"\bTooManyAssignmentsError\b|"
    r"(?:session|runtime)[ -]limit (?:exceeded|reached)|resource(?:s)? exhausted|"
    r"(?:no|insufficient) (?:available )?(?:capacity|resources)|"
    r"accelerator[^\r\n]*unavailable",
    re.IGNORECASE,
)


def allocation_denied_before_execution(log: str, session: str) -> bool:
    """Accept explicit allocator errors, never errors from an executed experiment."""
    # Upload is reached only after ensure_session succeeded, even if an earlier
    # internal allocation attempt printed a quota denial before succeeding.
    if re.search(r"^\+ colab (?:exec|upload)\b|^REMOTE_ARTIFACT_|^DONE\b", log, re.MULTILINE):
        return False
    allocation = re.search(
        r"^\+ colab new -s " + re.escape(session) + r"(?:\s|$)",
        log,
        re.MULTILINE,
    )
    return bool(allocation and ALLOCATION_CAPACITY_RE.search(log))


def utc_now() -> datetime:
    return datetime.now(UTC)


def parse_deadline(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("deadline must include its timezone")
    return parsed.astimezone(UTC)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_plan(plan: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    parse_deadline(plan["deadline"])
    session_retry = float(plan.get("session_retry_seconds", 0))
    if not math.isfinite(session_retry) or not 0 <= session_retry <= 3600:
        raise ValueError("session_retry_seconds must be finite and within 0..3600")
    prefix = plan["session_prefix"]
    sessions = plan["sessions"]
    if not isinstance(prefix, str) or not SAFE_ID.fullmatch(prefix):
        raise ValueError("session_prefix must be a short, explicit safe name")
    if not isinstance(sessions, list) or not 1 <= len(sessions) <= 3:
        raise ValueError("one to three sessions are required")
    if len(sessions) != len(set(sessions)):
        raise ValueError("sessions must be distinct")
    for session in sessions:
        if not SAFE_ID.fullmatch(session) or not session.startswith(prefix + "-"):
            raise ValueError(f"session outside supervisor prefix: {session!r}")
    adopt = plan.get("adopt_sessions", [])
    if not isinstance(adopt, list) or not set(adopt).issubset(sessions):
        raise ValueError("adopt_sessions must be an explicit subset of the exact session allowlist")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs must be a non-empty finite list")
    identifiers = [job["id"] for job in jobs]
    if len(identifiers) != len(set(identifiers)) or any(
        not SAFE_ID.fullmatch(identifier) for identifier in identifiers
    ):
        raise ValueError("job IDs must be safe and unique")
    graph: dict[str, list[str]] = {}
    for job in jobs:
        config = (root / job["config"]).resolve()
        if not config.is_relative_to(root.resolve()) or not config.is_file():
            raise ValueError(f"config must be an existing repository file: {config}")
        if config.suffix != ".toml":
            raise ValueError("each job must select one TOML config")
        import tomllib

        with config.open("rb") as handle:
            parsed_config = tomllib.load(handle)
        if "suite" in parsed_config or not parsed_config.get("run", {}).get("name"):
            raise ValueError("suite configs are not allowed: queue individual runs")
        dependencies = list(job.get("depends_on", []))
        condition = job.get("when")
        if condition:
            dependencies.append(condition["job"])
            if condition["op"] not in OPERATORS:
                raise ValueError("unsupported conditional comparison")
            relative = Path(condition["relative_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("condition file must be within the predecessor run")
        if any(dep not in identifiers or dep == job["id"] for dep in dependencies):
            raise ValueError("dependencies must refer to other queue jobs")
        graph[job["id"]] = dependencies
        for key, default in (("timeout_seconds", 3600), ("max_attempts", 1)):
            value = float(job.get(key, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive")
        attempts = job.get("max_attempts", 1)
        if int(attempts) != attempts or int(attempts) > 3:
            raise ValueError("max_attempts is bounded at three")
        for analysis in job.get("analysis", []):
            argv = analysis.get("argv")
            if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
                raise ValueError("analysis argv must be an explicit non-empty string list")
            if float(analysis.get("timeout_seconds", 300)) <= 0:
                raise ValueError("analysis timeout must be positive")
    visited: set[str] = set()

    def visit(identifier: str, active: set[str]) -> None:
        if identifier in active:
            raise ValueError("dependency cycle")
        if identifier in visited:
            return
        for dependency in graph[identifier]:
            visit(dependency, active | {identifier})
        visited.add(identifier)

    for identifier in graph:
        visit(identifier, set())
    return plan


def atomic_json(
    path: Path, payload: Any, *, replace_attempts: int = 8, retry_delay: float = 0.1
) -> None:
    """Retry Windows/DrvFS reader locks without discarding the complete snapshot."""
    if replace_attempts < 1:
        raise ValueError("replace_attempts must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temporary = Path(handle.name)
    for attempt in range(replace_attempts):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt + 1 == replace_attempts:
                # Keep this file for recovery/diagnosis; never truncate the old state.
                raise
            time.sleep(min(1.0, retry_delay * (2**attempt)))


class PersistenceUnavailable(RuntimeError):
    """Defer a new dispatch while retaining already-running remote work."""


class StateLock:
    """An OS lock released automatically even when the supervisor crashes."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a+b")

    def __enter__(self) -> StateLock:
        if os.name == "nt":
            import msvcrt

            self.handle.seek(0)
            if not self.handle.read(1):
                self.handle.write(b"\0")
                self.handle.flush()
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *args: Any) -> None:
        self.handle.close()


def condition_matches(condition: dict[str, Any], predecessor: dict[str, Any]) -> bool:
    run_dir = Path(predecessor["run_dir"]).resolve()
    path = (run_dir / condition["relative_path"]).resolve()
    if not path.is_relative_to(run_dir):
        raise ValueError("condition escaped the predecessor run")
    value = json.loads(path.read_text(encoding="utf-8"))
    for key in condition.get("json_key", "").split("."):
        if key:
            value = value[key]
    target = condition["value"]
    operation = condition["op"]
    if operation == "==":
        return value == target
    if operation == "!=":
        return value != target
    if operation == ">":
        return value > target
    if operation == ">=":
        return value >= target
    if operation == "<":
        return value < target
    return value <= target


def dependency_status(job: dict[str, Any], states: dict[str, Any]) -> str:
    dependencies = list(job.get("depends_on", []))
    if job.get("when"):
        dependencies.append(job["when"]["job"])
    for dependency in dependencies:
        status = states[dependency]["status"]
        if status in TERMINAL and status != "succeeded":
            return "blocked_dependency"
        if status != "succeeded":
            return "waiting"
    if job.get("when") and not condition_matches(job["when"], states[job["when"]["job"]]):
        return "skipped_condition"
    return "ready"


@dataclass
class Active:
    session: str
    job: dict[str, Any]
    process: subprocess.Popen
    handle: Any
    phase: str
    started: float
    timeout: float
    analysis_index: int = 0
    existing_runs: set[Path] = field(default_factory=set)


@dataclass
class AnalysisWaiting:
    """Retain the exact session lease, without starting a CPU timeout/process yet."""

    session: str
    job: dict[str, Any]
    analysis_index: int


class Supervisor:
    def __init__(
        self,
        plan_path: Path,
        state_path: Path,
        root: Path = ROOT,
        status_snapshot: Path | None = None,
    ):
        self.plan_path, self.state_path, self.root = plan_path, state_path, root.resolve()
        self.plan = validate_plan(json.loads(plan_path.read_text(encoding="utf-8")), self.root)
        self.deadline = parse_deadline(self.plan["deadline"])
        reserve = float(self.plan.get("cleanup_reserve_seconds", 150))
        if reserve < 30 * len(self.plan["sessions"]):
            raise ValueError("cleanup reserve must allow at least 30 seconds per owned session")
        self.stop_at = self.deadline - timedelta(seconds=reserve)
        self.state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {
                "version": 1,
                "jobs": {},
                "owned_sessions": [],
                "unavailable_sessions": [],
                "deadline": self.plan["deadline"],
                "session_prefix": self.plan["session_prefix"],
            }
        )
        if self.state["session_prefix"] != self.plan["session_prefix"]:
            raise ValueError("state belongs to another session prefix")
        if parse_deadline(self.state["deadline"]) != self.deadline:
            raise ValueError("resumed state must retain the same deadline")
        if not set(self.state["owned_sessions"]).issubset(self.plan["sessions"]):
            raise ValueError("state contains sessions outside the exact plan allowlist")
        self.active: dict[str, Active] = {}
        self.analysis_waiting: dict[str, AnalysisWaiting] = {}
        self.stopping = False
        self.status_snapshot = status_snapshot
        self.persistence_ok = True
        self.last_persistence_error: str | None = None
        self.last_snapshot_error: str | None = None
        self.last_checkpoint_at: dict[str, float] = {}
        self.state.setdefault("session_retry_at", {})
        self.state.setdefault("protected_sessions", {})
        self.merge_plan(self.plan)

    def event(self, kind: str, **fields: Any) -> None:
        now = utc_now()
        payload = {
            "utc": now.isoformat(),
            "kst": now.astimezone(timezone(timedelta(hours=9))).isoformat(),
            "event": kind,
            **fields,
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            with self.state_path.with_suffix(".events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError as exc:
            payload["event_log_write_error"] = str(exc)
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def save(self) -> bool:
        self.state["updated_at"] = utc_now().isoformat()
        self.state["active_sessions"] = {
            **{s: a.job["id"] for s, a in self.active.items()},
            **{s: a.job["id"] for s, a in self.analysis_waiting.items()},
        }
        self.state["cpu_analysis_active_job_ids"] = [
            a.job["id"] for a in self.active.values() if a.phase == "analysis"]
        self.state["cpu_analysis_waiting_job_ids"] = [
            a.job["id"] for a in self.analysis_waiting.values()]
        try:
            atomic_json(self.state_path, self.state)
        except OSError as exc:
            error = f"{type(exc).__name__}({exc.errno}): {exc.strerror or str(exc)}"
            self.persistence_ok = False
            if error != self.last_persistence_error:
                self.event(
                    "state_write_deferred",
                    error=error,
                    state_path=str(self.state_path),
                    action="keep active jobs running; defer new dispatch until state saves",
                )
                self.last_persistence_error = error
            return False
        if not self.persistence_ok:
            self.event("state_write_recovered")
        self.persistence_ok = True
        self.last_persistence_error = None
        if self.status_snapshot and self.status_snapshot.resolve() != self.state_path.resolve():
            try:
                atomic_json(self.status_snapshot, self.state, replace_attempts=4)
            except OSError as exc:
                error = f"{type(exc).__name__}({exc.errno}): {exc.strerror or str(exc)}"
                if error != self.last_snapshot_error:
                    self.event(
                        "status_snapshot_write_deferred",
                        error=error,
                        snapshot_path=str(self.status_snapshot),
                    )
                    self.last_snapshot_error = error
            else:
                if self.last_snapshot_error:
                    self.event("status_snapshot_write_recovered")
                self.last_snapshot_error = None
        return True

    def merge_plan(self, plan: dict[str, Any]) -> None:
        if (
            plan["sessions"] != self.plan["sessions"]
            or plan["deadline"] != self.plan["deadline"]
            or plan["session_prefix"] != self.plan["session_prefix"]
        ):
            raise ValueError("live reload may append jobs but cannot change sessions or deadline")
        if not set(self.state["jobs"]).issubset({job["id"] for job in plan["jobs"]}):
            raise ValueError("live reload cannot remove existing queue jobs")
        for job in plan["jobs"]:
            prior = self.state["jobs"].get(job["id"])
            if prior and prior["fingerprint"] != fingerprint(job):
                raise ValueError(f"existing job definition changed: {job['id']}")
        for job in plan["jobs"]:
            prior = self.state["jobs"].get(job["id"])
            if prior is None:
                self.state["jobs"][job["id"]] = {
                    "status": "pending",
                    "attempts": 0,
                    "fingerprint": fingerprint(job),
                    "config": job["config"],
                    "history": [],
                }
        self.plan = plan
        self.save()

    def command(self, argv: list[str], timeout: float = 20) -> subprocess.CompletedProcess:
        return subprocess.run(argv, cwd=self.root, capture_output=True, text=True, timeout=timeout)

    def session_backoff(self, session: str, reason: str) -> None:
        delay = float(self.plan.get("session_retry_seconds", 0))
        retry_at = min(self.stop_at, utc_now() + timedelta(seconds=delay))
        self.state["session_retry_at"][session] = retry_at.isoformat()
        self.event(
            "session_capacity_wait", session=session, reason=reason, retry_at=retry_at.isoformat()
        )
        self.save()

    def session_dispatchable(self, session: str) -> bool:
        """Probe exact names only; never execute/stop an external or BUSY kernel."""
        if session not in self.plan["sessions"]:
            raise ValueError("session outside the exact plan allowlist")
        if (session in self.active or session in self.analysis_waiting
                or session in self.state["protected_sessions"]):
            return False
        if not float(self.plan.get("session_retry_seconds", 0)):
            return session not in self.state["unavailable_sessions"]
        retry_at = self.state["session_retry_at"].get(session)
        if retry_at and utc_now() < parse_deadline(retry_at):
            return False
        if self.plan.get("remote_health_probes", False):
            from experiments.runners.artifact_transport import probe_existing_kernel

            health = probe_existing_kernel(session, timeout=15)
            code = health.get("health_code")
            ours = session in self.state["owned_sessions"]
            adoptable = session in self.plan.get("adopt_sessions", [])
            # A missing local name permits a *new* assignment, not a claim that
            # a formerly-running remote VM was deleted. Collection quarantine
            # was already checked above, and must never be reassigned here.
            new_name = code == "local_session_missing"
            if new_name or (code == "remote_idle" and (ours or adoptable)):
                self.state["session_retry_at"].pop(session, None)
                if session in self.state["unavailable_sessions"]:
                    self.state["unavailable_sessions"].remove(session)
                self.save()
                return True
            self.session_backoff(session, "kernel_health_" + str(code))
            return False
        try:
            result = self.command(["colab", "status", "-s", session])
            output = ((result.stdout or "") + (result.stderr or "")).lower()
            missing = bool(re.search(r"\bsession(?:\s+['\"][^'\"]+['\"])?\s+not found\b", output))
            idle = result.returncode == 0 and "status: idle" in output
            ours = session in self.state["owned_sessions"]
            adoptable = session in self.plan.get("adopt_sessions", [])
            if missing or (idle and (ours or adoptable)):
                self.state["session_retry_at"].pop(session, None)
                if session in self.state["unavailable_sessions"]:
                    self.state["unavailable_sessions"].remove(session)
                self.save()
                return True
            reason = "busy_or_external_session" if "status:" in output else "unverified_session"
        except (OSError, subprocess.TimeoutExpired):
            reason = "status_probe_failed"
        self.session_backoff(session, reason)
        return False

    def capacity_failed(self, active: Active) -> bool:
        if active.phase != "launch" or not float(self.plan.get("session_retry_seconds", 0)):
            return False
        state = self.state["jobs"][active.job["id"]]
        try:
            log = Path(state["log"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        if not allocation_denied_before_execution(log, active.session):
            return False
        active.handle.close()
        self.active.pop(active.session, None)
        state.update(
            status="retry_wait",
            attempts=max(0, int(state["attempts"]) - 1),
            allocation_failures=int(state.get("allocation_failures", 0)) + 1,
            failure_kind="allocation_capacity",
            error="allocator denied before remote execution",
        )
        self.session_backoff(active.session, "allocator_denied_before_remote_execution")
        state["retry_at"] = self.state["session_retry_at"][active.session]
        self.event(
            "allocation_retry_without_compute",
            job=active.job["id"],
            session=active.session,
            allocation_failures=state["allocation_failures"],
            attempts=state["attempts"],
        )
        self.save()
        return True

    def reserve(self, session: str) -> None:
        if session in self.state["owned_sessions"]:
            return
        if self.plan.get("remote_health_probes", False):
            from experiments.runners.artifact_transport import probe_existing_kernel

            health = probe_existing_kernel(session, timeout=15)
            missing = health.get("health_code") == "local_session_missing"
            adopted = (
                session in self.plan.get("adopt_sessions", [])
                and health.get("health_code") == "remote_idle"
            )
        else:
            result = self.command(["colab", "status", "-s", session])
            output = (result.stdout + result.stderr).lower()
            missing = "not found" in output
            adopted = session in self.plan.get("adopt_sessions", []) and "status: idle" in output
        if not missing and not adopted:
            raise RuntimeError(f"refusing to adopt existing or unverifiable session {session}")
        self.state["owned_sessions"].append(session)
        if not self.save():
            # No remote process has been started: leave this job pending.
            raise PersistenceUnavailable("session ownership could not be persisted")
        self.event("session_adopted" if adopted else "session_reserved", session=session)

    def stop_session(self, session: str) -> bool:
        if session not in self.plan["sessions"] or session not in self.state["owned_sessions"]:
            raise ValueError("refusing to stop a session not exactly owned by this supervisor")
        try:
            result = self.command(["colab", "stop", "-s", session], timeout=20)
            output = result.stdout + result.stderr
            success = result.returncode == 0 or "not found" in output.lower()
        except (subprocess.TimeoutExpired, OSError) as exc:
            success, output = False, str(exc)
        self.event(
            "session_stopped" if success else "session_stop_failed",
            session=session,
            output=output[-2000:],
        )
        if not success and session not in self.state["unavailable_sessions"]:
            self.state["unavailable_sessions"].append(session)
        self.save()
        return success

    def local_full_analysis_ready(self, run_dir: Path, job: dict, state: dict) -> dict | None:
        """Cheap transport proof only; it never substitutes for the scientific auditor."""
        try:
            run = run_dir.resolve()
            if not run.is_relative_to(self.root / "results/runs") or not job.get("analysis"):
                return None
            names = ("launcher_manifest.json", "collection_status.json", "exec_status.json",
                     "collection_receipt.json", "config.toml", "source.zip", "artifacts.zip",
                     "source_upload_receipt.json")
            if any(not (run / n).is_file() or (run / n).is_symlink() for n in names):
                return None
            def read(name):
                return json.loads((run / name).read_bytes())
            launcher, collection, execution, receipt = (
                read(n) for n in names[:4])
            config_raw = (self.root / job["config"]).read_bytes()
            config = tomllib.loads(config_raw.decode("utf8"))
            if (any(not isinstance(v, dict) for v in (launcher, collection, execution, receipt))
                    or (run / "config.toml").read_bytes() != config_raw
                    or launcher.get("session") != state.get("session")
                    or Path(launcher["config"]).resolve() != (self.root / job["config"]).resolve()
                    or launcher["payload"].get("source") != "archive"
                    or launcher["payload"].get("run_name") != config["run"]["name"]
                    or launcher["payload"].get("job") != config["run"]["job"]
                    or collection.get("status") != "collected"
                    or collection.get("compute_status") != "validated_complete"
                    or collection.get("session") != state.get("session")
                    or type(execution.get("returncode")) is not int or execution["returncode"] != 0
                    or execution.get("done_marker_seen") is not True
                    or execution.get("failure_codes") != []
                    or receipt.get("scope") != "full"
                    or receipt.get("remote_file_manifest_available") is not True
                    or receipt.get("not_collected_from_full_manifest") != []
                    or type(receipt.get("archive_bytes")) is not int):
                return None
            def sha_file(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            archive = run / "artifacts.zip"
            archive_sha = sha_file(archive)
            if (receipt["archive_bytes"] != archive.stat().st_size
                    or receipt.get("archive_sha256") != archive_sha
                    or execution.get("archive_sha256", archive_sha) != archive_sha):
                return None
            upload = read("source_upload_receipt.json")
            source_path = run / "source.zip"
            source_sha = sha_file(source_path)
            if (not isinstance(upload, dict)
                    or upload.get("status") != "verified_complete_source_upload"
                    or upload.get("session") != state.get("session")
                    or upload.get("source_sha256") != source_sha
                    or type(upload.get("source_size_bytes")) is not int
                    or upload["source_size_bytes"] != source_path.stat().st_size
                    or upload.get("original_source_bytes_changed") is not False
                    or upload.get("remote") != launcher["payload"].get("remote_source_archive")):
                return None
            with zipfile.ZipFile(run / "source.zip") as source:
                member = (self.root / job["config"]).resolve().relative_to(self.root).as_posix()
                source_names = [i.filename for i in source.infolist()]
                driver = launcher["payload"]["job_path"]
                driver_path = (self.root / driver).resolve()
                if (len(source_names) != len(set(source_names)) or source.testzip() is not None
                        or source.read(member) != config_raw
                        or not driver_path.is_relative_to(self.root) or not driver_path.is_file()
                        or source.read(driver) != driver_path.read_bytes()):
                    return None
            with zipfile.ZipFile(archive) as zipped:
                members = [i.filename for i in zipped.infolist() if not i.is_dir()]
                if len(members) != len(set(members)) or zipped.testzip() is not None:
                    return None
                manifest_raw = zipped.read("artifact_manifest.json")
                manifest = json.loads(manifest_raw)
                if (not isinstance(manifest, dict)
                        or manifest.get("run_name") != config["run"]["name"]
                        or manifest.get("job") != config["run"]["job"]
                        or type(manifest.get("job_returncode")) is not int
                        or manifest["job_returncode"] != 0
                        or not isinstance(collection.get("remote_run_dir"), str)
                        or not collection["remote_run_dir"]
                        or manifest.get("remote_run_dir") != collection.get("remote_run_dir")
                        or not isinstance(manifest.get("files"), list)):
                    return None
                declared = {item["name"]: item for item in manifest["files"]}
                if (len(declared) != len(manifest["files"])
                        or set(declared) != set(members) - {"artifact_manifest.json"}):
                    return None
                for name in members:
                    local = (run / "artifacts" / name).resolve()
                    if (not local.is_relative_to(run / "artifacts") or not local.is_file()
                            or (run / "artifacts" / name).is_symlink()):
                        return None
                    raw = zipped.read(name)
                    if local.read_bytes() != raw:
                        return None
                    if name in declared and (
                            type(declared[name].get("size")) is not int
                            or declared[name]["size"] != len(raw)
                            or declared[name].get("sha256") != hashlib.sha256(raw).hexdigest()):
                        return None
                    if name.endswith(".json"):
                        json.loads(raw)
                        info = receipt["json_files"][name]
                        if (type(info.get("size")) is not int or info["size"] != len(raw)
                                or info.get("sha256") != hashlib.sha256(raw).hexdigest()):
                            return None
            return {"scope": "verified_local_full_transport_only", "run_dir": str(run),
                    "archive_sha256": archive_sha, "source_zip_sha256": source_sha,
                    "config_sha256": hashlib.sha256(config_raw).hexdigest(),
                    "collection_receipt_sha256": sha_file(run / "collection_receipt.json"),
                    "scientific_audit_passed": False, "model_reexecuted": False}
        except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile):
            return None

    def recover(self) -> None:
        # This restart-only preflight must precede stopping *any* surviving
        # launcher. A stopped controller does not mean its children/VMs stopped.
        preserved_idle: set[str] = set()
        retired_missing: set[str] = set()
        local_full: dict[str, tuple[dict, Path, dict]] = {}
        for job in self.plan["jobs"]:
            state = self.state["jobs"][job["id"]]
            if state["status"] not in {
                    "running", "analyzing", "analysis_waiting", "collecting",
                    "awaiting_collection"}:
                continue
            try:
                run = Path(state["run_dir"]) if state.get("run_dir") else None
                if run is None:
                    matches = []
                    for path in (self.root / "results/runs").glob("*/launcher_manifest.json"):
                        saved = json.loads(path.read_bytes())
                        if (saved.get("session") == state.get("session")
                                and Path(saved["config"]).resolve()
                                == (self.root / job["config"]).resolve()):
                            matches.append(path.parent)
                    run = matches[0] if len(matches) == 1 else None
                proof = self.local_full_analysis_ready(run, job, state) if run else None
                if proof is not None:
                    session = state["session"]
                    if session in local_full:
                        raise RuntimeError("two interrupted jobs claim the same session lease")
                    local_full[session] = (job, run.resolve(), proof)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if self.plan.get("remote_health_probes", False):
            from experiments.runners.artifact_transport import probe_existing_kernel
            from experiments.runners.lost_runtime_recovery import retire_lost_registration_via_cli

            health = {
                session: probe_existing_kernel(session, timeout=15)
                for session in sorted(self.state["owned_sessions"])
            }
            if any(item.get("health_code") == "remote_busy" for item in health.values()):
                raise RuntimeError("cannot recover while an owned remote kernel is BUSY")
            for session, item in health.items():
                if item.get("health_code") == "remote_idle":
                    preserved_idle.add(session)
                elif (item.get("health_code") == "local_session_missing"
                      and session in local_full):
                    # Cache removal is performed by the separately authorized recovery tool.
                    # A missing local name has no remote process to stop or ownership to invent.
                    retired_missing.add(session)
                    if session in self.state["unavailable_sessions"]:
                        self.state["unavailable_sessions"].remove(session)
                elif (item.get("health_code") == "local_session_missing"
                      and session not in self.state["protected_sessions"]
                      and any(
                          prior.get("session") == session
                          and prior.get("failure_kind") == "artifact_collection_runtime_lost"
                          and prior.get("runtime_loss_evidence", {}).get("status")
                          == "retired_stale_local_registration"
                          and prior.get("full_verified_success") is False
                          for prior in self.state["jobs"].values()
                      )
                      and not any(
                          prior.get("session") == session
                          and prior.get("status") in {"running", "analyzing", "collecting"}
                          for prior in self.state["jobs"].values()
                      )):
                    retired_missing.add(session)
                elif session in local_full:
                    # Local transport proof grants CPU auditing, never remote ownership/dispatch.
                    if session not in self.state["unavailable_sessions"]:
                        self.state["unavailable_sessions"].append(session)
                    self.event("local_full_remote_unverified_preserved", session=session,
                               job=local_full[session][0]["id"], action="local audit only; no stop")
                elif session not in self.state["protected_sessions"]:
                    raise RuntimeError("cannot recover an unverified owned remote kernel")
            for session, identifier in list(self.state["protected_sessions"].items()):
                if session in preserved_idle or session in local_full:
                    continue
                job = next(item for item in self.plan["jobs"] if item["id"] == identifier)
                state = self.state["jobs"][identifier]
                if (state.get("status") != "awaiting_collection"
                        or state.get("session") != session or session in self.active):
                    continue
                result = retire_lost_registration_via_cli(
                    session, root=self.root, job=job, state=state,
                )
                if result.get("status") != "retired_stale_local_registration":
                    self.event("runtime_absence_unverified_preserved", session=session,
                               job=identifier, reason_code=result.get("reason_code"))
                    continue
                state.update(
                    status="failed", failure_kind="artifact_collection_runtime_lost",
                    error="runtime absent; verified full artifact collection unavailable",
                    finished_at=utc_now().isoformat(), runtime_loss_evidence=result,
                    scientific_checkpoint=result["checkpoint"], full_verified_success=False,
                )
                self.state["protected_sessions"].pop(session, None)
                self.state["session_retry_at"].pop(session, None)
                if session in self.state["unavailable_sessions"]:
                    self.state["unavailable_sessions"].remove(session)
                retired_missing.add(session)
                self.event("lost_runtime_local_registration_retired", session=session,
                           job=identifier, evidence=result,
                           action="retain checkpoint diagnostic; no remote deletion or success")
                if not self.save():
                    raise PersistenceUnavailable("runtime-loss decision could not be persisted")
        interrupted = [
            job
            for job in self.state["jobs"].values()
            if job["status"] in {
                "running", "analyzing", "analysis_waiting", "collecting", "awaiting_collection"}
        ]
        for state in interrupted:
            if state.get("session") in local_full:
                self.stop_recorded_analysis(state, local_full[state["session"]][0])
                continue
            # Unknown/absent protected kernels are still quarantined. Never
            # terminate a surviving collector while absence proof was refused.
            if state.get("session") in self.state["protected_sessions"]:
                continue
            self.stop_recorded_launcher(state)
        recoverable: dict[str, tuple[dict[str, Any], Path]] = {}
        for job in self.plan["jobs"]:
            state = self.state["jobs"][job["id"]]
            if state not in interrupted:
                continue
            if state.get("session") in local_full:
                continue
            try:
                run_dir = Path(state["run_dir"]) if state.get("run_dir") else None
                if run_dir is None:
                    matches = []
                    for manifest in (self.root / "results/runs").glob("*/launcher_manifest.json"):
                        data = json.loads(manifest.read_text(encoding="utf-8"))
                        if (
                            data.get("session") == state.get("session")
                            and Path(data["config"]).resolve()
                            == (self.root / job["config"]).resolve()
                        ):
                            matches.append(manifest.parent)
                    if matches:
                        run_dir = max(matches, key=lambda path: path.name)
                if run_dir is None:
                    continue
                marker = run_dir / "collection_status.json"
                metadata = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
                finished = state["status"] in {"collecting", "awaiting_collection"} or metadata.get(
                    "compute_status"
                ) in {
                    "complete",
                    "completed",
                    "succeeded",
                    "failed",
                    "completed_log_only",
                    "validated_complete",
                    "failed_or_incomplete",
                }
                if finished and run_dir.resolve().is_relative_to(self.root / "results/runs"):
                    if self.plan.get("remote_health_probes", False):
                        idle = state["session"] in preserved_idle
                    else:
                        status = self.command(["colab", "status", "-s", state["session"]])
                        idle = "status: idle" in (status.stdout + status.stderr).lower()
                    if idle:
                        recoverable[state["session"]] = (job, run_dir.resolve())
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
                continue
        stopped = {
            session: self.stop_session(session)
            # Includes the narrow crash window after spawning a launcher but before
            # its RUNNING state was persisted. Completed VMs are preserved for collection.
            for session in sorted(self.state["owned_sessions"])
            if session not in recoverable and session not in self.state["protected_sessions"]
            and session not in local_full
            and session not in preserved_idle and session not in retired_missing
        }
        for state in interrupted:
            if (
                state.get("session") in recoverable
                or state.get("session") in local_full
                or state.get("session") in self.state["protected_sessions"]
            ):
                continue
            state["status"] = (
                "retry_wait"
                if stopped.get(state["session"], False)
                and state["attempts"] < state.get("max_attempts", 1)
                else "failed"
            )
            state["error"] = (
                "supervisor interrupted; completed output unavailable, owned idle VM preserved"
                if state.get("session") in preserved_idle else
                "supervisor interrupted; owned remote session stopped before recovery"
            )
            state["retry_at"] = utc_now().isoformat()
        self.save()
        if not all(stopped.values()):
            raise RuntimeError("cannot resume safely: an owned remote session could not be stopped")
        for session, (job, run_dir, proof) in local_full.items():
            state = self.state["jobs"][job["id"]]
            state.update(run_dir=str(run_dir), local_full_analysis_recovery=proof)
            self.state["protected_sessions"].pop(session, None)
            # Re-audit from step0 after a controller interruption; no scientific stage is skipped.
            self.queue_analysis(AnalysisWaiting(session, job, 0))
            self.event("completed_local_full_preserved_for_analysis", job=job["id"],
                       session=session, scientific_audit_passed=False, model_reexecuted=False)
        for session, (job, run_dir) in recoverable.items():
            self.state["jobs"][job["id"]]["run_dir"] = str(run_dir)
            self.event("completed_compute_preserved_on_recovery", job=job["id"], session=session)
            self.collect(session, job)
        self.start_waiting_analysis()

    def stop_recorded_analysis(self, state: dict[str, Any], job: dict[str, Any]) -> None:
        """Handle only an exactly owned old CPU auditor; never kill a foreign/reused PID."""
        if os.name == "nt":
            return
        replacements = {"python": sys.executable, "repo_root": str(self.root),
                        "run_dir": state["run_dir"], "run_id": job["id"]}
        candidates = [[arg.format_map(replacements) for arg in step["argv"]]
                      for step in job.get("analysis", [])]
        surviving = self.surviving_analysis_processes(candidates)
        if not surviving:
            return
        pid = state.get("pid")
        if type(pid) is not int or pid <= 1 or set(surviving) != {pid}:
            raise RuntimeError("cannot resume while an unrecorded CPU auditor survives")
        argv = surviving[pid]
        if (state.get("session") not in self.state["owned_sessions"]
                or candidates.count(argv) != 1 or os.getpgid(pid) != pid):
            raise RuntimeError("cannot safely resume an unverified surviving CPU auditor")
        os.killpg(pid, signal.SIGKILL)
        self.event("orphan_analysis_stopped", pid=pid, job=job["id"],
                   action="exact analysis argv/owned process group; no remote operation")

    @staticmethod
    def surviving_analysis_processes(candidates: list[list[str]]) -> dict[int, list[str]]:
        """Read-only exact argv inventory closes the pre-PID-persistence crash window."""
        matches = {}
        for directory in Path("/proc").iterdir():
            if not directory.name.isdigit():
                continue
            try:
                argv = [v.decode("utf8") for v in (directory / "cmdline").read_bytes().split(b"\0")
                        if v]
            except FileNotFoundError:
                continue  # Process exited during this read-only inventory.
            except (OSError, UnicodeError):
                raise RuntimeError("cannot verify surviving CPU analysis processes") from None
            if argv in candidates:
                matches[int(directory.name)] = argv
        return matches

    def stop_recorded_launcher(self, state: dict[str, Any]) -> None:
        """Stop an orphan only after its exact repository/config/session argv matches."""
        if os.name == "nt" or not state.get("pid"):
            return  # Production Colab orchestration runs in WSL.
        pid = int(state["pid"])
        session = state.get("session")
        if pid <= 1 or session not in self.state["owned_sessions"]:
            return
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            script = str(self.root / "experiments/runners/launch_colab.py")
            config = str((self.root / state["config"]).resolve())
            regular = argv[1:3] == [script, config]
            collecting = (
                len(argv) >= 4
                and argv[1:3] == [script, "--collect-only"]
                and state.get("run_dir")
                and Path(argv[3]).resolve() == Path(state["run_dir"]).resolve()
            )
            if len(argv) < 6 or not (regular or collecting):
                return
            position = argv.index("--session")
            if argv[position + 1] != session or os.getpgid(pid) != pid:
                return
            os.killpg(pid, signal.SIGKILL)
            self.event("orphan_launcher_stopped", pid=pid, session=session)
        except (OSError, ValueError, IndexError, UnicodeError):
            return

    def spawn(
        self,
        session: str,
        job: dict[str, Any],
        argv: list[str],
        phase: str,
        timeout: float,
        *,
        analysis_index: int = 0,
        existing_runs: set[Path] | None = None,
    ) -> None:
        if session in self.active or session in self.analysis_waiting:
            raise RuntimeError("a session already has a running subprocess")
        if phase == "analysis" and any(a.phase == "analysis" for a in self.active.values()):
            raise RuntimeError("only one local scientific analysis may run at a time")
        state = self.state["jobs"][job["id"]]
        log_dir = self.state_path.parent / (self.state_path.stem + "_logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        suffix = ""
        if phase == "launch" and float(self.plan.get("session_retry_seconds", 0)):
            suffix = f"_dispatch{state.get('launch_invocations', 0)}"
        log_path = (
            log_dir / f"{job['id']}_attempt{state['attempts']}_{phase}{analysis_index}{suffix}.log"
        )
        handle = log_path.open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                argv,
                cwd=self.root,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
        except Exception:
            handle.close()
            raise
        self.active[session] = Active(
            session,
            job,
            process,
            handle,
            phase,
            time.monotonic(),
            timeout,
            analysis_index,
            existing_runs or set(),
        )
        state.update(
            status={"launch": "running", "collect": "collecting"}.get(phase, "analyzing"),
            session=session,
            pid=process.pid,
            log=str(log_path),
        )
        state["history"].append(
            {"phase": phase, "started_at": utc_now().isoformat(), "log": str(log_path)}
        )
        self.save()
        self.event(
            "process_started",
            session=session,
            job=job["id"],
            phase=phase,
            pid=process.pid,
            timeout_seconds=timeout,
        )

    def launch(self, session: str, job: dict[str, Any]) -> None:
        self.reserve(session)
        remaining = (self.stop_at - utc_now()).total_seconds()
        state = self.state["jobs"][job["id"]]
        if remaining <= 1:
            state["status"] = "skipped_deadline"
            self.save()
            return
        state["attempts"] += 1
        state["launch_invocations"] = int(state.get("launch_invocations", 0)) + 1
        if state.get("failure_kind") == "allocation_capacity":
            state.pop("failure_kind", None)
        state["max_attempts"] = int(job.get("max_attempts", 1))
        timeout = min(float(job.get("timeout_seconds", 3600)), remaining)
        collection_timeout = min(
            float(job.get("collection_timeout_seconds", 600)), max(30, timeout * 0.3)
        )
        argv = [
            sys.executable,
            str(self.root / "experiments/runners/launch_colab.py"),
            str(self.root / job["config"]),
            "--session",
            session,
            "--keep",
            "--exec-timeout",
            str(max(1, timeout - collection_timeout)),
            "--collection-timeout",
            str(collection_timeout),
            "--transfer-timeout",
            str(min(60, collection_timeout)),
            "--allocation-attempts",
            "2",
            "--allocation-retry-delay",
            "15",
        ]
        self.spawn(
            session,
            job,
            argv,
            "launch",
            timeout,
            existing_runs=set((self.root / "results/runs").glob("*")),
        )

    def collect(self, session: str, job: dict[str, Any]) -> None:
        """Retry retrieval, never model execution, for an already finished run."""
        state = self.state["jobs"][job["id"]]
        remaining = (self.stop_at - utc_now()).total_seconds()
        if remaining <= 5:
            state.update(status="failed", error="collection incomplete at deadline")
            self.save()
            return
        state["collection_attempts"] = int(state.get("collection_attempts", 0)) + 1
        state["collection_cycle_attempts"] = int(state.get("collection_cycle_attempts", 0)) + 1
        timeout = min(float(job.get("collection_timeout_seconds", 600)), remaining)
        argv = [
            sys.executable,
            str(self.root / "experiments/runners/launch_colab.py"),
            "--collect-only",
            state["run_dir"],
            "--kernel-full-archive",
            "--session",
            session,
            "--collection-timeout",
            str(max(1, timeout - 10)),
            "--transfer-timeout",
            str(min(60, timeout)),
        ]
        self.spawn(session, job, argv, "collect", timeout)

    def collection_failed(self, active: Active, reason: str) -> None:
        """Preserve the VM and retry only collection; do not consume a compute retry."""
        active.handle.close()
        self.active.pop(active.session, None)
        state = self.state["jobs"][active.job["id"]]
        self.state["protected_sessions"][active.session] = active.job["id"]
        try:
            if not state.get("run_dir"):
                state["run_dir"] = str(self.locate_run(active))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.event("collection_run_unresolved", job=active.job["id"], error=str(exc))
            self.capture_partial(active)
            self.await_collection(active.session, active.job, reason)
            return
        self.event(
            "collection_retry_without_recompute",
            job=active.job["id"],
            session=active.session,
            reason=reason,
        )
        if (
            int(state.get("collection_cycle_attempts", 0))
            < int(active.job.get("max_collection_attempts", 3))
            and (self.stop_at - utc_now()).total_seconds() > 30
        ):
            self.collect(active.session, active.job)
            return
        self.capture_partial(active)
        self.await_collection(active.session, active.job, reason)
        self.event(
            "collection_retry_limit",
            job=active.job["id"],
            action="preserve exact owned VM; back off and retry retrieval only before deadline",
        )

    def await_collection(self, session: str, job: dict[str, Any], reason: str) -> None:
        """Quarantine uncollected output; never reuse or stop its VM on a retry limit."""
        if session not in self.state["owned_sessions"] or session not in self.plan["sessions"]:
            raise ValueError("cannot preserve an unowned runtime")
        state = self.state["jobs"][job["id"]]
        delay = max(30, min(3600, float(self.plan.get("collection_retry_delay_seconds", 600))))
        state.update(
            status="awaiting_collection",
            error=reason,
            failure_kind="artifact_collection",
            collection_retry_at=min(self.stop_at, utc_now() + timedelta(seconds=delay)).isoformat(),
            collection_cycle_attempts=0,
        )
        self.state["protected_sessions"][session] = job["id"]
        self.event(
            "collection_preserved",
            session=session,
            job=job["id"],
            retry_at=state["collection_retry_at"],
        )
        self.save()

    def retry_preserved_collections(self) -> None:
        for session, identifier in list(self.state["protected_sessions"].items()):
            if session in self.active:
                continue
            state = self.state["jobs"][identifier]
            if (
                state.get("status") != "awaiting_collection"
                or not state.get("run_dir")
                or utc_now() < parse_deadline(state["collection_retry_at"])
            ):
                continue
            job = next(item for item in self.plan["jobs"] if item["id"] == identifier)
            self.collect(session, job)

    def locate_run(self, active: Active) -> Path:
        text = Path(self.state["jobs"][active.job["id"]]["log"]).read_text(
            encoding="utf-8", errors="replace"
        )
        match = re.search(r"Prepared runs:\s*\n- ([^\r\n]+)", text)
        if match:
            path = Path(match.group(1).strip()).resolve()
            if path.is_relative_to(self.root / "results/runs") and path.is_dir():
                return path
        matches = []
        for path in set((self.root / "results/runs").glob("*")) - active.existing_runs:
            manifest = path / "launcher_manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                if (
                    data.get("session") == active.session
                    and Path(data["config"]).resolve()
                    == (self.root / active.job["config"]).resolve()
                ):
                    matches.append(path)
        if len(matches) != 1:
            raise RuntimeError(f"cannot uniquely find collected run artifacts: {matches}")
        return matches[0].resolve()

    def analysis(self, active: Active, index: int) -> None:
        self.queue_analysis(AnalysisWaiting(active.session, active.job, index))

    def queue_analysis(self, pending: AnalysisWaiting) -> None:
        if pending.session in self.active or pending.session in self.analysis_waiting:
            raise RuntimeError("cannot queue analysis over an existing exact session lease")
        if not 0 <= pending.analysis_index < len(pending.job.get("analysis", [])):
            raise ValueError("existing scientific analysis step required")
        self.analysis_waiting[pending.session] = pending
        state = self.state["jobs"][pending.job["id"]]
        state.update(status="analysis_waiting", session=pending.session, pid=None,
                     analysis_index=pending.analysis_index,
                     analysis_queued_at=utc_now().isoformat())
        self.save()
        self.event("analysis_queued", job=pending.job["id"], session=pending.session,
                   analysis_index=pending.analysis_index,
                   action="retain GPU lease; timeout starts only at CPU process spawn")

    def start_waiting_analysis(self) -> None:
        if (self.stopping or not self.persistence_ok or not self.analysis_waiting
                or any(a.phase == "analysis" for a in self.active.values())):
            return
        session, pending = next(iter(self.analysis_waiting.items()))
        step = pending.job["analysis"][pending.analysis_index]
        state = self.state["jobs"][pending.job["id"]]
        replacements = {
            "python": sys.executable,
            "repo_root": str(self.root),
            "run_dir": state["run_dir"],
            "run_id": pending.job["id"],
        }
        argv = [argument.format_map(replacements) for argument in step["argv"]]
        timeout = min(
            float(step.get("timeout_seconds", 300)), (self.stop_at - utc_now()).total_seconds()
        )
        if timeout <= 0:
            return
        self.analysis_waiting.pop(session)
        try:
            self.spawn(session, pending.job, argv, "analysis", max(1, timeout),
                       analysis_index=pending.analysis_index)
        except Exception as exc:
            state.update(status="failed", error="analysis spawn " + type(exc).__name__)
            self.save()
            self.event("job_failed", job=pending.job["id"], reason=state["error"])

    @staticmethod
    def kill_process(active: Active) -> None:
        if active.process.poll() is None:
            if os.name == "nt":
                # Direct Python use on Windows is supported; operational Colab use runs in WSL.
                subprocess.run(
                    ["taskkill", "/PID", str(active.process.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
            else:
                try:
                    os.killpg(active.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            active.process.wait(timeout=10)

    def capture_partial(self, active: Active) -> None:
        """File transfers do not execute notebook cells, so BUSY checkpoint reads are safe."""
        import tomllib

        with (self.root / active.job["config"]).open("rb") as handle:
            config = tomllib.load(handle)
        name = config["run"]["name"]
        output_root = config.get("remote", {}).get("output_root", "/content/mindscopex_artifacts")
        partial_dir = (
            self.state_path.parent / (self.state_path.stem + "_partial") / active.job["id"]
        )
        partial_dir.mkdir(parents=True, exist_ok=True)
        collected = []
        for filename in (
            "baselines.json",
            "responses.json",
            "progress.json",
            "summary.json",
            "config_snapshot.json",
            "feature_bank.json",
            "runtime.json",
            "job.log",
        ):
            # Preserve enough time to stop every exact owned session before the requested deadline.
            available = (self.deadline - utc_now()).total_seconds() - 25 * len(
                self.state["owned_sessions"]
            )
            if available <= 1:
                break
            pending = partial_dir / (filename + ".pending")
            try:
                result = self.command(
                    [
                        "colab",
                        "download",
                        "-s",
                        active.session,
                        f"{output_root}/{name}/{filename}",
                        str(pending),
                    ],
                    timeout=min(5, available),
                )
                if result.returncode == 0:
                    if filename.endswith(".json"):
                        try:
                            json.loads(pending.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                    pending.replace(partial_dir / filename)
                    collected.append(filename)
            except (subprocess.TimeoutExpired, OSError):
                pass
            finally:
                pending.unlink(missing_ok=True)
        self.state["jobs"][active.job["id"]]["partial_dir"] = str(partial_dir)
        self.event("partial_artifacts", job=active.job["id"], files=collected)

    def failed(self, active: Active, reason: str, *, timed_out: bool = False) -> None:
        if (
            active.phase == "launch"
            and self.plan.get("remote_health_probes", False)
            and (
                active.session not in self.plan["sessions"]
                or active.session not in self.state["owned_sessions"]
            )
        ):
            raise ValueError("refusing to inspect an unowned remote kernel")
        if timed_out:
            self.kill_process(active)
        active.handle.close()
        self.active.pop(active.session, None)
        remote_stopped = True
        if active.phase == "launch":
            if timed_out:
                self.capture_partial(active)
            if self.plan.get("remote_health_probes", False):
                safe_health = {"source": "jupyter_rest"}
                try:
                    from experiments.runners.artifact_transport import probe_existing_kernel

                    health = probe_existing_kernel(active.session, timeout=15)
                    code = health.get("health_code")
                    safe_health["health_code"] = (
                        code
                        if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", code)
                        else "probe_unverified_metadata"
                    )
                    if health.get("execution_state") in ("idle", "busy", "starting", "dead"):
                        safe_health["execution_state"] = health["execution_state"]
                    if type(health.get("local_running")) is bool:
                        safe_health["local_running"] = health["local_running"]
                    if (
                        type(health.get("http_status")) is int
                        and 100 <= health["http_status"] <= 599
                    ):
                        safe_health["http_status"] = health["http_status"]
                    error_class = health.get("error_class")
                    if isinstance(error_class, str) and re.fullmatch(
                        r"[A-Za-z][A-Za-z0-9_]{0,79}", error_class
                    ):
                        safe_health["error_class"] = error_class
                except Exception as exc:
                    safe_health.update(
                        health_code="probe_unavailable", error_class=type(exc).__name__
                    )
                self.event(
                    "failed_remote_status",
                    session=active.session,
                    health=safe_health,
                )
            else:
                try:
                    status = self.command(["colab", "status", "-s", active.session])
                    self.event(
                        "failed_remote_status",
                        session=active.session,
                        output=(status.stdout + status.stderr)[-2000:],
                    )
                except (subprocess.TimeoutExpired, OSError):
                    pass
            remote_stopped = self.stop_session(active.session)
        state = self.state["jobs"][active.job["id"]]
        retry = (
            active.phase != "analysis"
            and remote_stopped
            and state["attempts"] < int(active.job.get("max_attempts", 1))
            and utc_now() < self.stop_at
            # In capacity-aware mode only proven pre-execution allocation
            # denials are retried; general/model errors must not be recomputed.
            and not float(self.plan.get("session_retry_seconds", 0))
        )
        state.update(
            status="retry_wait" if retry else "failed",
            error=reason,
            retry_at=(
                utc_now() + timedelta(seconds=float(active.job.get("retry_delay_seconds", 30)))
            ).isoformat(),
        )
        self.event("job_retry_wait" if retry else "job_failed", job=active.job["id"], reason=reason)
        self.save()

    def poll_active(self) -> None:
        for active in list(self.active.values()):
            returncode = active.process.poll()
            if returncode is None:
                if time.monotonic() - active.started >= active.timeout:
                    if active.phase == "collect":
                        self.kill_process(active)
                        self.collection_failed(active, "collection timeout")
                    else:
                        self.failed(active, f"{active.phase} timeout", timed_out=True)
                continue
            if (returncode == 75 and active.phase != "analysis"
                    or active.phase == "collect" and returncode):
                self.collection_failed(active, f"{active.phase} collection returned {returncode}")
                continue
            if returncode:
                if self.capacity_failed(active):
                    continue
                self.failed(active, f"{active.phase} returned {returncode}")
                continue
            active.handle.close()
            self.active.pop(active.session)
            state = self.state["jobs"][active.job["id"]]
            try:
                if active.phase in {"launch", "collect"}:
                    state["run_dir"] = str(self.locate_run(active))
                    self.state["protected_sessions"].pop(active.session, None)
                    index = 0
                else:
                    index = active.analysis_index + 1
                if index < len(active.job.get("analysis", [])):
                    self.analysis(active, index)
                else:
                    state.update(status="succeeded", finished_at=utc_now().isoformat())
                    self.event("job_succeeded", job=active.job["id"], run_dir=state["run_dir"])
                    self.save()
            except Exception as exc:
                self.failed(active, str(exc))
        self.start_waiting_analysis()

    def checkpoint_active(self) -> None:
        interval = float(self.plan.get("checkpoint_interval_seconds", 600))
        if interval <= 0:
            return
        for active in list(self.active.values()):
            if active.phase != "launch":
                continue
            now = time.monotonic()
            prior = self.last_checkpoint_at.get(active.session, active.started)
            if now - prior < interval:
                continue
            self.last_checkpoint_at[active.session] = now
            self.capture_partial(active)

    def ready_jobs(self) -> list[dict[str, Any]]:
        ready = []
        for job in self.plan["jobs"]:
            state = self.state["jobs"][job["id"]]
            if state["status"] not in {"pending", "retry_wait"}:
                continue
            if (
                state["status"] == "retry_wait"
                and state.get("failure_kind") != "allocation_capacity"
                and utc_now() < parse_deadline(state["retry_at"])
            ):
                continue
            try:
                status = dependency_status(job, self.state["jobs"])
            except (KeyError, ValueError, OSError, TypeError) as exc:
                state.update(status="failed", error=f"conditional follow-up unreadable: {exc}")
                self.event("condition_error", job=job["id"], error=str(exc))
                continue
            if status in TERMINAL:
                state["status"] = status
                self.event(status, job=job["id"])
            elif status == "ready":
                ready.append(job)
        self.save()
        return ready

    def cleanup(self, reason: str) -> None:
        self.stopping = True
        for active in list(self.active.values()):
            self.kill_process(active)
            active.handle.close()
            self.state["jobs"][active.job["id"]].update(
                status="skipped_deadline" if reason == "deadline" else "failed",
                error=f"supervisor stopped: {reason}",
            )
        for active in list(self.active.values()):
            if active.phase in {"launch", "collect"}:
                self.capture_partial(active)
        self.active.clear()
        for waiting in self.analysis_waiting.values():
            self.state["jobs"][waiting.job["id"]].update(
                status="skipped_deadline" if reason == "deadline" else "failed",
                error=f"supervisor stopped before CPU analysis: {reason}",
            )
        self.analysis_waiting.clear()
        for session in self.state["owned_sessions"]:
            self.stop_session(session)
        if reason == "deadline":
            for state in self.state["jobs"].values():
                if state["status"] not in TERMINAL:
                    state["status"] = "skipped_deadline"
        self.state["supervisor_status"] = reason
        self.save()
        self.event("supervisor_stopped", reason=reason)

    def run(self) -> None:
        self.recover()
        self.state["supervisor_status"] = "running"
        self.save()
        self.event(
            "supervisor_started",
            deadline=self.deadline.isoformat(),
            stop_dispatch_at=self.stop_at.isoformat(),
        )
        exhausted_at: float | None = None
        last_heartbeat = time.monotonic()
        reason = "queue_exhausted"
        try:
            while True:
                if utc_now() >= self.stop_at:
                    reason = "deadline"
                    break
                # A producer atomically replaces the queue when new meaningful configurations exist.
                try:
                    plan = validate_plan(
                        json.loads(self.plan_path.read_text(encoding="utf-8")), self.root
                    )
                    self.merge_plan(plan)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if self.state.get("last_reload_error") != str(exc):
                        self.event("plan_reload_rejected", error=str(exc))
                        self.state["last_reload_error"] = str(exc)
                self.poll_active()
                self.retry_preserved_collections()
                self.checkpoint_active()
                ready = self.ready_jobs()
                for session in self.plan["sessions"]:
                    if session in self.active or session in self.analysis_waiting:
                        continue
                    if not ready:
                        break
                    if not self.persistence_ok:
                        break
                    if not self.session_dispatchable(session):
                        continue
                    job = ready.pop(0)
                    if (self.stop_at - utc_now()).total_seconds() < float(
                        job.get("min_remaining_seconds", 180)
                    ):
                        self.state["jobs"][job["id"]]["status"] = "skipped_deadline"
                        self.event("skipped_deadline", job=job["id"])
                        continue
                    try:
                        self.launch(session, job)
                    except PersistenceUnavailable as exc:
                        self.event("dispatch_deferred", job=job["id"], error=str(exc))
                        break
                    except Exception as exc:
                        if session in self.active:
                            self.failed(self.active[session], str(exc))
                        else:
                            self.state["jobs"][job["id"]].update(status="failed", error=str(exc))
                            if session not in self.state["unavailable_sessions"]:
                                self.state["unavailable_sessions"].append(session)
                            self.event("launch_preflight_failed", job=job["id"], error=str(exc))
                            self.save()
                terminal = all(state["status"] in TERMINAL for state in self.state["jobs"].values())
                all_unavailable = len(self.state["unavailable_sessions"]) == len(
                    self.plan["sessions"]
                )
                if (
                    all_unavailable
                    and not self.active
                    and not self.analysis_waiting
                    and not float(self.plan.get("session_retry_seconds", 0))
                ):
                    reason = "sessions_unavailable"
                    break
                if terminal and not self.active and not self.analysis_waiting:
                    if exhausted_at is None:
                        exhausted_at = time.monotonic()
                        self.event("queue_exhausted_waiting_for_extension")
                    if time.monotonic() - exhausted_at >= float(
                        self.plan.get("queue_extension_grace_seconds", 30)
                    ):
                        break
                else:
                    exhausted_at = None
                if time.monotonic() - last_heartbeat >= 60:
                    self.event(
                        "heartbeat",
                        active=self.state["active_sessions"],
                        counts={
                            status: sum(s["status"] == status for s in self.state["jobs"].values())
                            for status in {s["status"] for s in self.state["jobs"].values()}
                        },
                    )
                    last_heartbeat = time.monotonic()
                time.sleep(2)
        except KeyboardInterrupt:
            reason = "interrupted"
        except Exception:
            reason = "supervisor_error"
            raise
        finally:
            self.cleanup(reason)


def watchdog(
    plan_path: Path,
    state_path: Path,
    *,
    status_snapshot: Path | None = None,
    max_restarts: int = 6,
    retry_delay: float = 30,
    root: Path = ROOT,
) -> str:
    """Restart an unexpectedly exited controller; its ownership recovery prevents overlap."""
    if not 0 <= max_restarts <= 20 or not 0 <= retry_delay <= 60:
        raise ValueError("watchdog restarts must be 0..20 and retry delay 0..60 seconds")
    plan = validate_plan(json.loads(plan_path.read_text(encoding="utf-8")), root)
    deadline = parse_deadline(plan["deadline"])
    argv = [
        sys.executable,
        str(root / "experiments/runners/overnight_research.py"),
        "--plan",
        str(plan_path),
        "--state",
        str(state_path),
    ]
    if status_snapshot:
        argv += ["--status-snapshot", str(status_snapshot)]

    def emit(event: str, **fields: Any) -> None:
        print(json.dumps({"utc": utc_now().isoformat(), "event": event, **fields}), flush=True)

    def stop_child(child: subprocess.Popen) -> None:
        if child.poll() is None:
            # Controller SIGTERM handler performs its exact-owned-session cleanup.
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
                emit("watchdog_controller_forced_exit")

    child: subprocess.Popen | None = None
    with StateLock(state_path.with_suffix(".watchdog.lock")):
        try:
            for restart in range(max_restarts + 1):
                if utc_now() >= deadline:
                    emit("watchdog_stopped", reason="deadline")
                    return "deadline"
                child = subprocess.Popen(argv, cwd=root)
                emit("watchdog_controller_started", pid=child.pid, restart=restart)
                while child.poll() is None:
                    remaining = (deadline - utc_now()).total_seconds()
                    if remaining <= 0:
                        emit("watchdog_controller_deadline", pid=child.pid)
                        stop_child(child)
                        return "deadline"
                    time.sleep(min(2, remaining))
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    state = {}
                status = state.get("supervisor_status")
                emit("watchdog_controller_exited", returncode=child.returncode, status=status)
                if child.returncode == 0 and status in {
                    "deadline",
                    "queue_exhausted",
                    "sessions_unavailable",
                    "interrupted",
                }:
                    emit("watchdog_stopped", reason=status)
                    return status
                if restart == max_restarts:
                    emit("watchdog_stopped", reason="restart_limit")
                    return "restart_limit"
                remaining = (deadline - utc_now()).total_seconds()
                if remaining > 0:
                    time.sleep(min(retry_delay, remaining))
        except KeyboardInterrupt:
            if child is not None:
                stop_child(child)
            emit("watchdog_stopped", reason="interrupted")
            return "interrupted"
    return "deadline"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--status-snapshot",
        type=Path,
        help="Best-effort public state copy; keep --state on a native filesystem.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--watchdog",
        action="store_true",
        help="Restart an unexpectedly exited supervisor, with ownership-safe recovery.",
    )
    parser.add_argument("--watchdog-max-restarts", type=int, default=6)
    parser.add_argument("--watchdog-retry-delay", type=float, default=30)
    args = parser.parse_args()
    plan = validate_plan(json.loads(args.plan.read_text(encoding="utf-8")))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "deadline": plan["deadline"],
                    "sessions": plan["sessions"],
                    "jobs": [job["id"] for job in plan["jobs"]],
                },
                indent=2,
            )
        )
        return
    if shutil.which("colab") is None:
        parser.error(
            "colab CLI must be available; run this supervisor in the Colab-enabled WSL shell"
        )

    def request_shutdown(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_shutdown)
    if args.watchdog:
        outcome = watchdog(
            args.plan.resolve(),
            args.state.resolve(),
            status_snapshot=args.status_snapshot.resolve() if args.status_snapshot else None,
            max_restarts=args.watchdog_max_restarts,
            retry_delay=args.watchdog_retry_delay,
        )
        if outcome == "restart_limit":
            raise SystemExit(1)
        return
    with StateLock(args.state.with_suffix(".lock")):
        Supervisor(
            args.plan.resolve(),
            args.state.resolve(),
            status_snapshot=args.status_snapshot.resolve() if args.status_snapshot else None,
        ).run()


if __name__ == "__main__":
    main()

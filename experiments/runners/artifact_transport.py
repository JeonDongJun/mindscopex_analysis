"""Bounded Colab artifact collection, independent of model execution.

The Contents API and the Python kernel can disagree about file visibility.
The fallback reads only approved experiment outputs from the same idle kernel,
in bounded chunks. Base64 payloads are captured privately, never tee'd to logs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

COLLECTION_EXIT_CODE = 75
PROTOCOL = "MINDSCOPEX_ARTIFACT "
CRITICAL_JSON_NAMES = (
    "summary.json",
    "progress.json",
    "baselines.json",
    "responses.json",
    "cohort.json",
    "config_snapshot.json",
    "case_selection.json",
    "provenance_validation.json",
    "runtime.json",
    "manifest.json",
    "family_summary.json",
    "artifact_manifest.json",
    "selected_features.json",
    "sparse_activations.json",
    "feature_trends.json",
    "feature_overlaps.json",
    "behavior_inventory.json",
    "identity_audit.json",
    "random_active_audit.json",
    "group_summary.json",
    "prompt_token_ids.json",
    "feature_bank_source.json",
    "frozen_source_metadata.json",
    "frozen_group.json",
    "all_feature_scores.json",
    "paired_mode_changes.json",
    "checkpoint_manifest.json",
    "original_cohort.json",
    "partition_members.json",
    "positions.json",
    "scan_universe.json",
    "attributions.json",
    "answer_scores.json",
    "finite_differences.json",
    "path_audit.json",
    "gradient_status.json",
    "residual_gradients.json",
)


class ArtifactCollectionError(RuntimeError):
    """Remote computation must not be restarted merely because collection failed."""

    exit_code = COLLECTION_EXIT_CODE

    def __init__(self, message: str, *, run_dir: Path, metadata: dict[str, Any]):
        super().__init__(message)
        self.run_dir = run_dir
        self.metadata = metadata


class KernelRecoveryBlocked(RuntimeError):
    """A recovery helper must not be queued behind a busy or unknown kernel."""

    def __init__(self, health_code: str):
        self.health_code = health_code
        super().__init__(f"kernel recovery requires verified remote IDLE: {health_code}")


@dataclass(frozen=True)
class CollectionPolicy:
    command_timeout: float = 45.0
    total_timeout: float = 600.0
    attempts: int = 2
    retry_delay: float = 2.0
    chunk_bytes: int = 196608
    max_archive_bytes: int = 512 * 1024 * 1024
    max_unpacked_bytes: int = 1024 * 1024 * 1024
    kernel_full_archive: bool = False
    kernel_only: bool = False

    def __post_init__(self) -> None:
        if self.command_timeout <= 0 or self.total_timeout <= 0 or self.attempts < 1:
            raise ValueError("collection timeouts and attempts must be positive")
        if self.retry_delay < 0 or not 1 <= self.chunk_bytes <= 262144:
            raise ValueError("retry delay must be non-negative; chunks must be <=256 KiB")
        if self.max_archive_bytes <= 0 or self.max_unpacked_bytes <= 0:
            raise ValueError("archive size limits must be positive")


def render_kernel_health_probe(session: str, timeout: float) -> str:
    """Local, read-only probe. Never expose proxy URLs, tokens or response bodies.

    CLI `status` only reports SessionState.running and also prunes local state.
    Query the exact existing kernel without calling sync/new/restart/execute.
    """
    return """\
import json
import re
import urllib.error
import urllib.parse
import urllib.request
result = {"source": "jupyter_rest", "health_code": "probe_unavailable"}
try:
    from colab_cli.state import StateStore
    state = StateStore().get(@SESSION@)
    if state is None or state.name != @SESSION@:
        result["health_code"] = "local_session_missing"
    elif not state.kernel_id or not re.fullmatch(r"[A-Za-z0-9_-]+", state.kernel_id):
        result["health_code"] = "kernel_id_missing"
    else:
        result["local_running"] = bool(state.running)
        url = urllib.parse.urlsplit(state.url)
        if url.scheme not in ("http", "https") or not url.netloc or not state.token:
            raise ValueError("invalid_connection_metadata")
        request = urllib.request.Request(
            state.url.rstrip("/") + "/api/kernels/" + state.kernel_id + "?" +
                urllib.parse.urlencode({"authuser": "0", "colab-runtime-proxy-token": state.token}),
            headers={"Authorization": "token " + state.token,
                     "X-Colab-Runtime-Proxy-Token": state.token,
                     "X-Colab-Client-Agent": "colab-cli"},
        )
        with urllib.request.urlopen(request, timeout=@TIMEOUT@) as response:
            body = response.read(65537)
        if len(body) > 65536:
            raise ValueError("oversized_health_response")
        kernel = json.loads(body)
        if kernel.get("id") != state.kernel_id:
            result["health_code"] = "kernel_identity_mismatch"
        else:
            execution = kernel.get("execution_state")
            if execution in ("idle", "busy", "starting", "dead"):
                result["execution_state"] = execution
                result["health_code"] = "remote_" + execution
            else:
                result["health_code"] = "remote_state_unknown"
except urllib.error.HTTPError as error:
    result["health_code"] = ("remote_auth_rejected" if error.code in (401, 403)
                             else "remote_kernel_missing" if error.code == 404
                             else "remote_http_error")
    result["http_status"] = error.code
except Exception as error:
    result["error_class"] = type(error).__name__
print(json.dumps(result, separators=(",", ":")))
""".replace("@SESSION@", repr(session)).replace("@TIMEOUT@", repr(timeout))


def _kernel_health_command(session: str, timeout: float) -> list[str]:
    executable = shutil.which("colab")
    interpreter = sys.executable
    if executable:
        try:
            first_line = Path(executable).read_text(encoding="utf-8").splitlines()[0]
            candidate = first_line[2:].strip() if first_line.startswith("#!") else ""
            if candidate and Path(candidate).is_file():
                interpreter = candidate
        except (OSError, UnicodeError, IndexError):
            pass
    return [interpreter, "-c", render_kernel_health_probe(session, min(10.0, timeout))]


def _parse_kernel_health(result: subprocess.CompletedProcess) -> dict[str, Any]:
    if result.returncode or len(result.stdout or "") > 4096:
        return {"health_code": "probe_command_failed", "source": "jupyter_rest"}
    health = json.loads(result.stdout or "")
    return {
        key: health[key]
        for key in (
            "health_code",
            "source",
            "execution_state",
            "local_running",
            "http_status",
            "error_class",
        )
        if key in health
    }


def probe_existing_kernel(session: str, *, timeout: float = 15.0) -> dict[str, Any]:
    """Read the named existing kernel only; never assign, prune, execute or stop.

    remote_idle/remote_busy are actual Jupyter execution states.
    local_session_missing means registration is absent, not proof VM is gone.
    Returned metadata contains no URL/token/body. Unknown states fail closed.
    """
    if not session or timeout <= 0:
        raise ValueError("an exact session name and positive timeout are required")
    try:
        result = subprocess.run(
            _kernel_health_command(session, timeout),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return _parse_kernel_health(result)
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
        return {
            "health_code": "probe_unavailable",
            "source": "jupyter_rest",
            "error_class": type(exc).__name__,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_archive(
    path: Path, *, expected_sha256: str | None, policy: CollectionPolicy
) -> dict[str, Any]:
    size = path.stat().st_size
    if not 0 < size <= policy.max_archive_bytes:
        raise ValueError("archive size outside approved bounds")
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("archive checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if sum(info.file_size for info in infos) > policy.max_unpacked_bytes:
            raise ValueError("archive unpacked size outside approved bounds")
        for info in infos:
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in info.filename:
                raise ValueError("unsafe archive member path")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("archive contains a symbolic link")
        if archive.testzip() is not None:
            raise ValueError("archive CRC validation failed")
        return {
            "size": size,
            "sha256": digest,
            "crc_verified": True,
            "remote_sha256_verified": expected_sha256 is not None,
            "members": [info.filename for info in infos],
        }


def json_collection_receipt(artifacts: Path, members: list[str]) -> dict[str, Any]:
    """Validate JSON/digests and record counts without logging any answer text."""
    receipt: dict[str, Any] = {"json_files": {}, "baseline_rows": None, "intervention_rows": None}
    parsed: dict[str, Any] = {}
    for name in members:
        if not name.endswith(".json"):
            continue
        path = artifacts / name
        value = json.loads(path.read_text(encoding="utf-8"))
        parsed[name] = value
        info: dict[str, Any] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
        if isinstance(value, list):
            info["rows"] = len(value)
            records = [row for row in value if isinstance(row, dict)]
            info["unique_case_ids"] = len({row["case_id"] for row in records if "case_id" in row})
            groups = {row["semantic_group"] for row in records if "semantic_group" in row}
            info["unique_semantic_groups"] = len(groups) if groups else None
        receipt["json_files"][name] = info
    for name, key in (("baselines.json", "baseline_rows"), ("responses.json", "intervention_rows")):
        if name in parsed:
            if not isinstance(parsed[name], list):
                raise ValueError(f"{name} must contain an array of records")
            receipt[key] = len(parsed[name])
    manifest = parsed.get("artifact_manifest.json", {})
    absent = []
    if isinstance(manifest, dict):
        for expected in manifest.get("files", []):
            name = expected["name"]
            if name not in members:
                absent.append(name)
                continue
            path = artifacts / name
            if path.stat().st_size != expected["size"] or sha256_file(path) != expected["sha256"]:
                raise ValueError("collected artifact differs from remote file manifest")
    receipt["not_collected_from_full_manifest"] = absent
    receipt["remote_file_manifest_available"] = "artifact_manifest.json" in parsed
    summary = parsed.get("summary.json", {})
    if isinstance(summary, dict):
        for expected_key, receipt_key, label in (
            ("n_baselines", "baseline_rows", "baseline"),
            ("n_interventions", "intervention_rows", "intervention"),
        ):
            if expected_key in summary:
                expected = int(summary[expected_key])
                actual = receipt[receipt_key]
                if (actual is None and expected != 0) or (
                    actual is not None and expected != actual
                ):
                    raise ValueError(f"{label} count disagrees with completed summary")
    return receipt


def render_kernel_reader(request: dict[str, Any]) -> str:
    """Self-contained, read-only kernel helper except for a critical-results ZIP."""
    return """\
import base64 as _artifact_b64
import hashlib as _artifact_hash
import json as _artifact_json
import os as _artifact_os
import zipfile as _artifact_zip
from pathlib import Path as _ArtifactPath
_artifact_request = _artifact_json.loads(@REQUEST_JSON@)
try:
    _artifact_root = _ArtifactPath(_artifact_request["run_dir"]).resolve()
    if not _artifact_root.is_relative_to(_ArtifactPath("/content")):
        raise ValueError("unapproved_root")
    _artifact_path = _ArtifactPath(_artifact_request["path"]).resolve()
    _artifact_allowed = {_ArtifactPath(p).resolve() for p in _artifact_request["allowed_paths"]}
    if _artifact_path not in _artifact_allowed:
        raise ValueError("unapproved_path")
    _artifact_op = _artifact_request["operation"]
    if _artifact_op == "critical":
        _artifact_names = _artifact_request["critical_names"]
        _artifact_files = []
        _artifact_total = 0
        for _artifact_name in _artifact_names:
            _artifact_item = _artifact_root / _artifact_name
            if _artifact_item.is_file() and not _artifact_item.is_symlink():
                _artifact_total += _artifact_item.stat().st_size
                _artifact_files.append((_artifact_name, _artifact_item))
        if not _artifact_files or _artifact_total > _artifact_request["max_unpacked_bytes"]:
            raise ValueError("critical_outputs_missing_or_oversized")
        def _artifact_sources():
            _artifact_source_data = []
            for _artifact_name, _artifact_item in _artifact_files:
                _artifact_h = _artifact_hash.sha256()
                with _artifact_item.open("rb") as _artifact_s:
                    for _artifact_b in iter(lambda: _artifact_s.read(1048576), b""):
                        _artifact_h.update(_artifact_b)
                _artifact_source_data.append({"name": _artifact_name,
                    "size": _artifact_item.stat().st_size, "sha256": _artifact_h.hexdigest()})
            return _artifact_source_data
        _artifact_fingerprint = _artifact_sources()
        _artifact_sources_path = _ArtifactPath(str(_artifact_path) + ".sources.json")
        _artifact_old_fingerprint = None
        if _artifact_sources_path.is_file():
            try:
                _artifact_old_fingerprint = _artifact_json.loads(
                    _artifact_sources_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        if not _artifact_path.is_file() or _artifact_old_fingerprint != _artifact_fingerprint:
            _artifact_new_path = _ArtifactPath(str(_artifact_path) + "." +
                _artifact_request["request_id"] + ".tmp")
            with _artifact_zip.ZipFile(
                _artifact_new_path, "w", compression=_artifact_zip.ZIP_DEFLATED
            ) as _artifact_z:
                for _artifact_name, _artifact_item in _artifact_files:
                    _artifact_z.write(_artifact_item, _artifact_name)
            if _artifact_sources() != _artifact_fingerprint:
                _artifact_new_path.unlink(missing_ok=True)
                raise ValueError("critical_source_changed_during_snapshot")
            _artifact_os.replace(_artifact_new_path, _artifact_path)
            _artifact_sources_path.write_text(_artifact_json.dumps(_artifact_fingerprint),
                                             encoding="utf-8")
        _artifact_op = "describe"
    _artifact_stat = _artifact_path.stat()
    if (not _artifact_path.is_file() or
        not 0 < _artifact_stat.st_size <= _artifact_request["max_archive_bytes"]):
        raise ValueError("archive_missing_or_oversized")
    if _artifact_op == "describe":
        _artifact_digest = _artifact_hash.sha256()
        with _artifact_path.open("rb") as _artifact_stream:
            for _artifact_block in iter(lambda: _artifact_stream.read(1048576), b""):
                _artifact_digest.update(_artifact_block)
        _artifact_result = {
            "kind": "metadata", "path": str(_artifact_path), "size": _artifact_stat.st_size,
            "mtime_ns": _artifact_stat.st_mtime_ns, "sha256": _artifact_digest.hexdigest()
        }
    elif _artifact_op == "chunk":
        _artifact_offset = int(_artifact_request["offset"])
        _artifact_length = int(_artifact_request["length"])
        if (_artifact_stat.st_size != _artifact_request["expected_size"] or
            _artifact_stat.st_mtime_ns != _artifact_request["expected_mtime_ns"] or
            not 0 <= _artifact_offset < _artifact_stat.st_size or
            not 1 <= _artifact_length <= 262144):
            raise ValueError("file_changed_or_bad_chunk")
        with _artifact_path.open("rb") as _artifact_stream:
            _artifact_stream.seek(_artifact_offset)
            _artifact_data = _artifact_stream.read(_artifact_length)
        _artifact_result = {"kind": "chunk", "offset": _artifact_offset,
                            "sha256": _artifact_hash.sha256(_artifact_data).hexdigest(),
                            "data": _artifact_b64.b64encode(_artifact_data).decode("ascii")}
    else:
        raise ValueError("unapproved_operation")
except Exception as _artifact_error:
    _artifact_result = {"kind": "error", "error": type(_artifact_error).__name__}
_artifact_result["request_id"] = _artifact_request["request_id"]
print("MINDSCOPEX_ARTIFACT " + _artifact_json.dumps(
    _artifact_result, separators=(",", ":")
), flush=True)
""".replace("@REQUEST_JSON@", repr(json.dumps(request, ensure_ascii=True)), 1)


def parse_kernel_response(stdout: str, request_id: str, *, max_characters: int) -> dict[str, Any]:
    if len(stdout) > max_characters:
        raise ValueError("kernel response exceeded output limit")
    matches = []
    for line in stdout.splitlines():
        if line.startswith(PROTOCOL):
            item = json.loads(line[len(PROTOCOL) :])
            if not isinstance(item, dict):
                raise ValueError("invalid kernel response type")
            if item.get("request_id") == request_id:
                matches.append(item)
    if len(matches) != 1 or matches[0].get("kind") == "error":
        raise ValueError("kernel artifact protocol failed")
    return matches[0]


class ArtifactCollector:
    def __init__(
        self,
        *,
        run_dir: Path,
        session: str,
        remote_run_dir: str,
        remote_archives: tuple[str, str],
        policy: CollectionPolicy,
        expected_sha256: str | None = None,
    ):
        self.run_dir = run_dir
        self.session = session
        self.remote_run_dir = remote_run_dir
        self.remote_archives = remote_archives
        self.policy = policy
        self.expected_sha256 = expected_sha256
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        for remote in (remote_run_dir, *remote_archives):
            path = PurePosixPath(remote)
            if not path.is_absolute() or ".." in path.parts or path.parts[:2] != ("/", "content"):
                raise ValueError("artifact paths must be absolute paths under /content")
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def remaining(self) -> float:
        value = self.policy.total_timeout - (time.monotonic() - self.started)
        if value <= 0:
            raise TimeoutError("artifact collection deadline exceeded")
        return value

    def command(self, argv: list[str]) -> subprocess.CompletedProcess:
        # NEVER tee this output: kernel results contain private base64 payloads.
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=min(self.policy.command_timeout, self.remaining()),
        )

    def event(self, **details: Any) -> None:
        self.events.append(
            {"elapsed_seconds": round(time.monotonic() - self.started, 3), **details}
        )

    def delay(self) -> None:
        time.sleep(min(self.policy.retry_delay, self.remaining()))

    def _contents(self, remote: str, local: Path) -> dict[str, Any] | None:
        for attempt in range(1, self.policy.attempts + 1):
            try:
                result = self.command(["colab", "download", "-s", self.session, remote, str(local)])
                if result.returncode == 0:
                    verified = verify_archive(
                        local,
                        expected_sha256=self.expected_sha256,
                        policy=self.policy,
                    )
                    self.event(
                        transport="contents_api", path=remote, attempt=attempt, status="verified"
                    )
                    return verified
                diagnostic = (result.stdout or "") + (result.stderr or "")
                kind = (
                    "contents_not_found"
                    if re.search(
                        r"not found|\b404\b",
                        diagnostic,
                        re.IGNORECASE,
                    )
                    else "contents_command_failed"
                )
                self.event(transport="contents_api", path=remote, attempt=attempt, status=kind)
            except (subprocess.TimeoutExpired, OSError, ValueError, zipfile.BadZipFile) as exc:
                self.event(
                    transport="contents_api",
                    path=remote,
                    attempt=attempt,
                    status=type(exc).__name__,
                )
            if attempt < self.policy.attempts:
                self.delay()
        return None

    def ensure_kernel_idle(self) -> None:
        health = self.probe_kernel_state()
        self.event(transport="kernel_health", **health)
        if health.get("health_code") != "remote_idle":
            raise KernelRecoveryBlocked(str(health.get("health_code", "probe_unavailable")))

    def probe_kernel_state(self) -> dict[str, Any]:
        try:
            result = self.command(
                _kernel_health_command(
                    self.session, min(self.policy.command_timeout, self.remaining())
                )
            )
            return _parse_kernel_health(result)
        except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as exc:
            return {
                "health_code": "probe_unavailable",
                "source": "jupyter_rest",
                "error_class": type(exc).__name__,
            }

    def kernel_request(self, operation: str, path: str, **kwargs: Any) -> dict[str, Any]:
        # Also check after a timed-out helper: the previous kernel request may
        # still be running even though the local CLI process has timed out.
        self.ensure_kernel_idle()
        request_id = secrets.token_hex(12)
        request = {
            "operation": operation,
            "request_id": request_id,
            "path": path,
            "run_dir": self.remote_run_dir,
            "allowed_paths": [*self.remote_archives, self.remote_run_dir + ".critical.zip"],
            "critical_names": list(CRITICAL_JSON_NAMES),
            "max_archive_bytes": self.policy.max_archive_bytes,
            "max_unpacked_bytes": self.policy.max_unpacked_bytes,
            **kwargs,
        }
        helper = self.run_dir / "collection_helper.py"
        helper.write_text(render_kernel_reader(request), encoding="utf-8")
        result = self.command(
            [
                "colab",
                "exec",
                "-s",
                self.session,
                "--timeout",
                str(min(self.policy.command_timeout, self.remaining())),
                "-f",
                str(helper),
            ]
        )
        if result.returncode != 0:
            self.event(
                transport="kernel_helper",
                status="exec_command_failed",
                returncode=result.returncode,
            )
            raise RuntimeError("kernel artifact helper failed")
        return parse_kernel_response(
            result.stdout or "",
            request_id,
            max_characters=self.policy.chunk_bytes * 2 + 65536,
        )

    def _kernel(self, remote: str, local: Path, *, critical: bool) -> dict[str, Any]:
        self.ensure_kernel_idle()
        metadata = self.kernel_request("critical" if critical else "describe", remote)
        if metadata.get("kind") != "metadata" or metadata.get("path") != remote:
            raise ValueError("unexpected kernel archive metadata")
        size = int(metadata["size"])
        if not 0 < size <= self.policy.max_archive_bytes or not re.fullmatch(
            r"[0-9a-f]{64}", metadata["sha256"]
        ):
            raise ValueError("invalid kernel archive metadata")
        if not critical and self.expected_sha256 and metadata["sha256"] != self.expected_sha256:
            raise ValueError("remote archive checksum changed")
        partial = local.with_suffix(".partial")
        partial_meta = local.with_suffix(".partial.json")
        old_metadata = {}
        if partial_meta.is_file():
            try:
                old_metadata = json.loads(partial_meta.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        resumable = (
            partial.is_file()
            and all(
                old_metadata.get(key) == metadata.get(key) for key in ("path", "size", "sha256")
            )
            and partial.stat().st_size <= size
        )
        if not resumable:
            if partial.is_file() and partial.stat().st_size:
                # Keep the old recovery attempt when remote outputs changed.
                old_digest = str(old_metadata.get("sha256", "unknown"))
                suffix = old_digest[:16] if re.fullmatch(r"[0-9a-f]{64}", old_digest) else "unknown"
                saved = partial.with_name(partial.name + ".stale-" + suffix)
                if not saved.exists():
                    os.replace(partial, saved)
                if partial_meta.is_file():
                    saved_meta = saved.with_name(saved.name + ".json")
                    if not saved_meta.exists():
                        os.replace(partial_meta, saved_meta)
            partial.write_bytes(b"")
        partial_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        offset = partial.stat().st_size
        resumed_bytes = offset
        chunks_received = 0
        largest_chunk_bytes = 0
        self.event(
            transport="kernel_chunks",
            path=remote,
            status="metadata_verified",
            size=size,
            sha256=metadata["sha256"],
            resumed_bytes=offset,
        )
        with partial.open("ab") as stream:
            while offset < size:
                length = min(self.policy.chunk_bytes, size - offset)
                last_error: Exception | None = None
                for attempt in range(1, self.policy.attempts + 1):
                    try:
                        reply = self.kernel_request(
                            "chunk",
                            remote,
                            offset=offset,
                            length=length,
                            expected_size=size,
                            expected_mtime_ns=metadata["mtime_ns"],
                        )
                        if reply.get("kind") != "chunk" or reply.get("offset") != offset:
                            raise ValueError("unexpected kernel chunk offset")
                        block = base64.b64decode(reply["data"], validate=True)
                        if (
                            len(block) != length
                            or hashlib.sha256(block).hexdigest() != reply["sha256"]
                        ):
                            raise ValueError("kernel chunk checksum mismatch")
                        stream.write(block)
                        stream.flush()
                        offset += len(block)
                        chunks_received += 1
                        largest_chunk_bytes = max(largest_chunk_bytes, len(block))
                        last_error = None
                        break
                    except (
                        subprocess.TimeoutExpired,
                        OSError,
                        RuntimeError,
                        ValueError,
                        KeyError,
                        TypeError,
                    ) as exc:
                        last_error = exc
                        self.event(
                            transport="kernel_chunks",
                            status=type(exc).__name__,
                            offset=offset,
                            attempt=attempt,
                        )
                        if attempt < self.policy.attempts:
                            self.delay()
                if last_error is not None:
                    raise last_error
        verified = verify_archive(partial, expected_sha256=metadata["sha256"], policy=self.policy)
        os.replace(partial, local)
        self.event(
            transport="kernel_chunks",
            path=remote,
            status="verified",
            size=size,
            chunks_received=chunks_received,
            largest_chunk_bytes=largest_chunk_bytes,
            resumed_bytes=resumed_bytes,
        )
        return {
            **verified,
            "chunks_received": chunks_received,
            "largest_chunk_bytes": largest_chunk_bytes,
            "resumed_bytes": resumed_bytes,
        }

    def collect(self) -> dict[str, Any]:
        # The launcher publishes this candidate only after validating every JSON
        # receipt. Failed retrieval must never overwrite previously verified data.
        local = self.run_dir / "artifacts.candidate.zip"
        if not self.policy.kernel_only:
            for remote in self.remote_archives:
                verified = self._contents(remote, local)
                if verified is not None:
                    return {
                        "archive": str(local),
                        "transport": "contents_api",
                        "scope": "full",
                        **verified,
                    }
        # Save analysis-critical JSON first. Binary tensor recovery is explicitly
        # opt-in, so a huge archive cannot consume the entire recovery deadline.
        critical_remote = self.remote_run_dir + ".critical.zip"
        if self.policy.kernel_full_archive:
            targets = [(self.remote_archives[0], False), (critical_remote, True)]
        else:
            targets = [(critical_remote, True)]
        for remote, critical in targets:
            try:
                verified = self._kernel(remote, local, critical=critical)
                return {
                    "archive": str(local),
                    "transport": "kernel_chunks",
                    "scope": "critical_json" if critical else "full",
                    **verified,
                }
            except (
                subprocess.TimeoutExpired,
                TimeoutError,
                OSError,
                RuntimeError,
                ValueError,
                zipfile.BadZipFile,
                KeyError,
                TypeError,
            ) as exc:
                self.event(
                    transport="kernel_chunks",
                    path=remote,
                    status=type(exc).__name__,
                    **(
                        {"health_code": exc.health_code}
                        if isinstance(exc, KernelRecoveryBlocked)
                        else {}
                    ),
                )
                if isinstance(exc, KernelRecoveryBlocked):
                    raise
        raise RuntimeError("bounded artifact collection failed; preserve the same remote session")

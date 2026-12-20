"""Finite, GET-only progress sampler for seven exact research session names.

Reads existing CLI registrations and authenticated assignments, then only each
owned active job's progress.json through Jupyter Contents GET. Never executes
cells, runs CLI commands, refreshes registrations, or changes campaign state.
The receipt is activity evidence only, never a FULL/scientific result.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import tomllib
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/runtime/feature_remote_progress_20261031.json")
DEADLINE = datetime(2026, 11, 1, 8, tzinfo=UTC)
MONITOR_END = DEADLINE + timedelta(minutes=5)
HTTP_TIMEOUT = 8
MAX_BYTES = 2 * 1024 * 1024
SIZES = {
    "2b": "Qwen/Qwen3.5-2B",
    "9b": "Qwen/Qwen3.5-9B",
    "27b": "Qwen/Qwen3.5-27B",
    "35ba3b": "Qwen/Qwen3.5-35B-A3B",
}
MAIN_SLOTS = {
    "jfactor1031-a": SIZES["35ba3b"],
    "jfactor1031-b": SIZES["9b"],
    "jfactor1031-c": SIZES["27b"],
    "jfactor1031-d": SIZES["2b"],
}
SESSIONS = (*MAIN_SLOTS, "jread1031-a", "jread1031-b", "jread1031-c")
CAMPAIGNS = {"main": "factorial_mechanism_20261031", "aux": "trap_readability_aux_20261031"}
MAIN_ID = re.compile(
    r"research_20261031_factorial_c(\d{2,3})_mechanism_(discovery|confirmation)_(2b|9b|27b|35ba3b)"
)
AUX_ID = re.compile(r"research_20261031_trap_readability_b(\d{2,3})_c(01|02)_(2b|9b|27b|35ba3b)")
STAGES = {
    "model_load",
    "loading",
    "native_OFF",
    "OFF_behavior",
    "ON_behavior",
    "complete",
    "verified_one_token_recapture",
    "DISC_structural_pool_then_actual_ablation",
    "fixed_policy_no_refit_confirmation",
    "frozen_SAE_CONFIRM_interventions",
    "DISC_answer_aware_clean_state_localization_not_steering",
    "frozen_mechanism_CONFIRM_interventions",
}
GENERATION_STAGES = STAGES - {"model_load", "loading", "complete"}


class SafeError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def require(condition, code):
    if not condition:
        raise SafeError(code)


def value(record, name, default=None):
    return record.get(name, default) if isinstance(record, dict) else getattr(record, name, default)


def read(path, limit=32 * 1024 * 1024):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "local_json_too_large")
    result = json.loads(raw)
    require(isinstance(result, dict), "local_json_object_required")
    return result


def parse_deadline(text):
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def scoped_config(root, relative):
    require(isinstance(relative, str) and bool(relative), "config_path_missing")
    raw = Path(root) / relative
    path = raw.resolve()
    base = (Path(root) / "experiments/configs").resolve()
    require(
        not Path(relative).is_absolute()
        and path.is_relative_to(base)
        and not any(p.is_symlink() for p in (raw, *raw.parents)),
        "config_path_outside_scope",
    )
    payload = path.read_bytes()
    require(len(payload) <= 1024 * 1024, "config_too_large")
    return tomllib.loads(payload.decode()), hashlib.sha256(payload).hexdigest()


def targets_for(root, native_root, scope):
    """Validate local scope before any network/CLI-cache reads."""
    directory = CAMPAIGNS[scope]
    native = Path(native_root) / directory
    if (native / "stop_requested.json").exists():
        return [], True
    state_path = native / "state.json"
    if not state_path.exists():
        state_path = Path(root) / "results/analysis" / directory / "state.json"
    state = read(state_path)
    plan = read(Path(root) / "experiments/queues" / (directory + ".json"))
    expected_sessions = set(MAIN_SLOTS) if scope == "main" else set(SESSIONS[4:])
    require(
        set(plan.get("sessions", [])) == expected_sessions
        and set(state.get("owned_sessions", [])) <= expected_sessions
        and plan.get("adopt_sessions", []) == []
        and parse_deadline(plan.get("deadline")) == DEADLINE
        and parse_deadline(state.get("deadline")) == DEADLINE,
        "exact_campaign_names_and_finite_deadline_required",
    )
    jobs = {j["id"]: j for j in plan.get("jobs", [])}
    active = state.get("active_sessions") or {}
    require(set(active) <= expected_sessions, "active_session_outside_scope")
    targets = []
    for session, job_id in active.items():
        row, job = state.get("jobs", {}).get(job_id, {}), jobs.get(job_id, {})
        if (
            session not in state.get("owned_sessions", [])
            or row.get("session") != session
            or row.get("status") not in {"running", "launching", "awaiting_remote_completion"}
            or job_id in state.get("cpu_analysis_active_job_ids", [])
            or job_id in state.get("cpu_analysis_waiting_job_ids", [])
        ):
            continue
        match = (MAIN_ID if scope == "main" else AUX_ID).fullmatch(job_id)
        require(match is not None and int(match[1]) < 256, "exact_job_name_required")
        model = SIZES[match[3]]
        require(job.get("model_id") == model, "queue_job_model_mismatch")
        if scope == "main":
            require(
                MAIN_SLOTS[session] == model
                and job.get("cycle_index") == int(match[1])
                and job.get("phase") == "mechanism_" + match[2],
                "main_slot_job_mismatch",
            )
        else:
            require(
                (session == "jread1031-a") == (model == SIZES["2b"])
                and job.get("batch_index") == int(match[1])
                and job.get("chunk") == int(match[2]),
                "aux_slot_job_mismatch",
            )
        config, config_sha = scoped_config(root, job.get("config"))
        require(
            config.get("run", {}).get("name") == job_id
            and config.get("model", {}).get("id") == model
            and config.get("remote", {}).get("output_root") == "/content/mindscopex_artifacts",
            "exact_run_model_remote_path_required",
        )
        require(row.get("config") == job["config"], "state_config_mismatch")
        targets.append(
            {
                "session": session,
                "job_id": job_id,
                "model_id": model,
                "scope": scope,
                "requested_gpu": "T4" if model == SIZES["2b"] else "G4",
                "config_sha256": config_sha,
                "contents_path": f"content/mindscopex_artifacts/{job_id}/progress.json",
            }
        )
    return targets, False


def connection(cached, target):
    require(
        cached is not None and value(cached, "name") == target["session"], "cached_name_mismatch"
    )
    fields = {key: value(cached, key) for key in ("endpoint", "kernel_id", "url", "token")}
    require(all(isinstance(v, str) and v for v in fields.values()), "cached_connection_incomplete")
    require(
        re.fullmatch(r"[A-Za-z0-9_-]{1,256}", fields["kernel_id"]) is not None,
        "cached_kernel_identity_invalid",
    )
    gpu = value(cached, "accelerator")
    require(
        str(getattr(gpu, "value", gpu)).upper() == target["requested_gpu"], "cached_gpu_mismatch"
    )
    parsed = urllib.parse.urlsplit(fields["url"])
    require(
        parsed.scheme == "https"
        and parsed.hostname
        and parsed.hostname.endswith((".googleusercontent.com", ".colab.dev"))
        and parsed.port in (None, 443)
        and not parsed.username
        and not parsed.password
        and not parsed.query
        and not parsed.fragment
        and all(piece not in {".", ".."} for piece in parsed.path.split("/"))
        and re.fullmatch(r"[A-Za-z0-9_/-]*", parsed.path) is not None,
        "cached_proxy_identity_invalid",
    )
    return fields


def bounded_body(response, *, limit=MAX_BYTES, monotonic=time.monotonic):
    require(response.status_code == 200, "http_status_not_200")
    declared = response.headers.get("Content-Length")
    if declared is not None:
        require(declared.isdigit() and int(declared) <= limit, "http_body_too_large")
    started, blocks, total = monotonic(), [], 0
    for block in response.iter_content(chunk_size=16384):
        require(monotonic() - started <= HTTP_TIMEOUT, "http_body_deadline_exceeded")
        total += len(block)
        require(total <= limit, "http_body_too_large")
        blocks.append(block)
    require(monotonic() - started <= HTTP_TIMEOUT, "http_body_deadline_exceeded")
    return b"".join(blocks)


def authenticated_assignments(*, token_path=None, clock=None, get=None):
    # Do not access common.state.client: its auth helper can refresh/write tokens
    # or start an interactive login. The existing credential owner handles that.
    if get is None:
        import requests

        get = requests.get
    clock = clock or (lambda: datetime.now(UTC))
    token_path = token_path or Path(os.path.expanduser("~/.config/colab-cli/token.json"))
    cached = read(token_path, limit=65536)
    token, expires = cached.get("token"), parse_deadline(cached.get("expiry"))
    require(
        isinstance(token, str)
        and 0 < len(token) <= 32768
        and re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token) is not None
        and expires is not None
        and expires.tzinfo is not None
        and (expires - clock()).total_seconds() > 30,
        "existing_access_token_missing_or_expired_no_auto_refresh",
    )
    with get(
        "https://colab.research.google.com/tun/m/assignments",
        params={"authuser": "0"},
        headers={
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "Authorization": "Bearer " + token,
        },
        timeout=(3, HTTP_TIMEOUT),
        stream=True,
        allow_redirects=False,
    ) as response:
        raw = bounded_body(response, limit=1024 * 1024)
    if raw.startswith(b")]}'"):
        raw = raw.split(b"\n", 1)[1]
    result = json.loads(raw)
    rows = result.get("assignments")
    require(isinstance(rows, list), "assignment_list_invalid")
    return rows


def verify_assignment(identity, target, assignments):
    require(isinstance(assignments, list), "assignment_list_invalid")
    matches = [a for a in assignments if value(a, "endpoint") == identity["endpoint"]]
    require(len(matches) == 1, "owned_endpoint_not_uniquely_assigned")
    assigned = matches[0]
    gpu = value(assigned, "accelerator")
    proxy = value(assigned, "runtimeProxyInfo", value(assigned, "runtime_proxy_info", {}))
    require(
        str(getattr(gpu, "value", gpu)).upper() == target["requested_gpu"]
        and isinstance(value(proxy, "url"), str)
        and value(proxy, "url").rstrip("/") == identity["url"].rstrip("/"),
        "assignment_proxy_or_gpu_mismatch",
    )


def contents_get(identity, target):
    import requests

    url = identity["url"].rstrip("/") + "/api/contents/" + target["contents_path"]
    headers = {
        "Authorization": "token " + identity["token"],
        "X-Colab-Runtime-Proxy-Token": identity["token"],
        "X-Colab-Client-Agent": "colab-cli",
    }
    with requests.get(
        url,
        params={"authuser": "0", "colab-runtime-proxy-token": identity["token"], "content": "1"},
        headers=headers,
        timeout=(3, HTTP_TIMEOUT),
        stream=True,
        allow_redirects=False,
    ) as response:
        raw = bounded_body(response)
    envelope = json.loads(raw)
    require(
        isinstance(envelope, dict)
        and envelope.get("type") == "file"
        and envelope.get("name") == "progress.json"
        and envelope.get("path", "").lstrip("/") == target["contents_path"],
        "contents_file_identity_mismatch",
    )
    content = envelope.get("content")
    require(isinstance(content, str), "contents_text_required")
    if envelope.get("format") == "base64":
        content = base64.b64decode("".join(content.split()), validate=True)
    else:
        require(envelope.get("format") == "text", "contents_format_invalid")
    require(len(content) <= MAX_BYTES, "decoded_progress_too_large")
    progress = json.loads(content)
    require(isinstance(progress, dict), "progress_object_required")
    return progress


def number(value):
    return value if type(value) is int and 0 <= value <= 10**9 else None


def sanitize(progress, target, now):
    if target["scope"] == "main":
        require(
            progress.get("source_run_name") == target["job_id"]
            and progress.get("model_id") == target["model_id"],
            "progress_job_model_mismatch",
        )
    stage = progress.get("stage") if progress.get("stage") in STAGES else "unclassified_stage"
    counts = {
        "completed": number(progress.get("completed", progress.get("current_baselines_generated"))),
        "total": number(progress.get("total", progress.get("n_cases"))),
        "actual_generation_calls": number(progress.get("actual_generation_calls")),
        "n_baselines": number(
            progress.get("n_baselines", progress.get("current_baselines_generated"))
        ),
    }
    complete = progress.get("complete") is True
    failed = progress.get("failed") is True or bool(progress.get("failure"))
    generated = any(isinstance(n, int) and n > 0 for k, n in counts.items() if k != "total")
    running = stage in GENERATION_STAGES and generated and not complete and not failed
    return {
        "session": target["session"],
        "job_id": target["job_id"],
        "model_id": target["model_id"],
        "run_dir": None,
        "status": "failed_observed"
        if failed
        else "complete_observed"
        if complete
        else "running"
        if running
        else "loading_or_generation_unproven",
        "stage": stage,
        "count": counts,
        "failure": "remote_failure_recorded" if failed else None,
        "complete": complete,
        "failed": failed,
        "generation_evidence": running,
        "observed_at_utc": now.isoformat(),
        "config_sha256": target["config_sha256"],
        "FULL_verified": False,
        "artifact_snapshot_verified": False,
    }


def sample_once(
    root=ROOT,
    *,
    native_root=Path("/home/jdj98/mindscopex_supervision"),
    store=None,
    fetch=authenticated_assignments,
    getter=contents_get,
    now=None,
    clock=None,
):
    clock = clock or (lambda: datetime.now(UTC))
    now = now or clock()
    targets, stopped, errors, samples = [], {}, [], []
    if now < MONITOR_END:
        for scope in CAMPAIGNS:
            try:
                selected, stopped[scope] = targets_for(root, native_root, scope)
                targets.extend(selected)
            except Exception:
                stopped[scope] = False
                errors.append({"scope": scope, "code": "local_scope_unavailable"})
    if targets:
        try:
            if store is None:
                from colab_cli.state import StateStore

                store = StateStore()
            assignments = fetch()
        except Exception as exc:
            assignments = None
            errors.append(
                {
                    "scope": "authenticated_assignments",
                    "code": exc.code
                    if isinstance(exc, SafeError)
                    else "redacted_authentication_error",
                }
            )
        for target in targets:
            if clock() >= MONITOR_END:
                break
            try:
                require(assignments is not None, "authenticated_assignments_unavailable")
                identity = connection(store.get(target["session"]), target)
                verify_assignment(identity, target, assignments)
                progress = getter(identity, target)
                require(
                    connection(store.get(target["session"]), target) == identity,
                    "cached_identity_changed_during_get",
                )
                latest, is_stopped = targets_for(root, native_root, target["scope"])
                require(not is_stopped and target in latest, "active_job_changed_during_get")
                samples.append(sanitize(progress, target, clock()))
            except Exception as exc:
                samples.append(
                    {
                        "session": target["session"],
                        "job_id": target["job_id"],
                        "model_id": target["model_id"],
                        "run_dir": None,
                        "status": "progress_unavailable",
                        "stage": "unknown",
                        "count": dict.fromkeys(
                            ("completed", "total", "actual_generation_calls", "n_baselines")
                        ),
                        "failure": None,
                        "complete": None,
                        "failed": None,
                        "generation_evidence": False,
                        "FULL_verified": False,
                        "observation_error": exc.code
                        if isinstance(exc, SafeError)
                        else "redacted_observation_error",
                    }
                )
    return {
        "kind": "read_only_live_progress_sample_not_complete_native_proof",
        "observed_at_utc": clock().isoformat(),
        "freshness_limit_seconds": 600,
        "method": "read_only_contents_GET",
        "remote_runtime_mutated": False,
        "artifact_snapshot_verified": False,
        "completed_native_proof": False,
        "samples": samples,
        "scope_errors": errors,
        "campaign_stop_requested": stopped,
        "experiment_deadline_utc": DEADLINE.isoformat(),
        "monitor_end_utc": MONITOR_END.isoformat(),
        "phase": "ended"
        if clock() >= MONITOR_END
        else "cleanup"
        if clock() >= DEADLINE
        else "monitoring",
        "chat_push": False,
    }


class ProcessLock:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.handle = Path(path).open("a+b")

    def __enter__(self):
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

    def __exit__(self, *args):
        self.handle.close()


def save(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        pending = Path(stream.name)
    os.replace(pending, path)


def watch(
    root=ROOT,
    *,
    output=None,
    native_root=Path("/home/jdj98/mindscopex_supervision"),
    once=False,
    clock=None,
    sleeper=None,
    sample=sample_once,
):
    clock, sleeper = clock or (lambda: datetime.now(UTC)), sleeper or time.sleep
    path = Path(output) if output else Path(root) / OUTPUT
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessLock(path.with_suffix(".watch.lock")):
        while True:
            started = clock()
            result = sample(root, native_root=native_root, clock=clock)
            save(path, result)
            stopped = result.get("campaign_stop_requested", {})
            if once or clock() >= MONITOR_END or all(stopped.get(k) for k in CAMPAIGNS):
                return result
            wait = min(
                60 - max(0, (clock() - started).total_seconds()),
                max(0, (MONITOR_END - clock()).total_seconds()),
            )
            if wait > 0:
                sleeper(wait)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--native-root", type=Path, default=Path("/home/jdj98/mindscopex_supervision")
    )
    args = parser.parse_args(argv)
    logging.disable(logging.CRITICAL)
    try:
        result = watch(args.root, output=args.output, native_root=args.native_root, once=args.once)
    except (BlockingIOError, PermissionError):
        print(json.dumps({"status": "progress_monitor_locked_or_output_unavailable"}))
        return 2
    print(
        json.dumps(
            {
                "phase": result["phase"],
                "samples": len(result["samples"]),
                "generation_observed": sum(
                    r.get("generation_evidence") is True for r in result["samples"]
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

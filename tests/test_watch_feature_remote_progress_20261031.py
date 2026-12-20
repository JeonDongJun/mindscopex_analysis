"""CPU-only: no real CLI/cache/network access or remote mutation."""

import base64
import copy
import json
from datetime import UTC, datetime, timedelta

import pytest

from scripts import watch_feature_remote_progress_20261031 as monitor

NOW = datetime(2026, 10, 31, 14, 30, tzinfo=UTC)
SESSION = "jfactor1031-d"
JOB = "research_20261031_factorial_c07_mechanism_discovery_2b"
MODEL = monitor.SIZES["2b"]
PRIVATE = "PRIVATE_SECRET_MUST_NOT_APPEAR"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture(root, *, scope="main"):
    main = scope == "main"
    job_id = JOB if main else "research_20261031_trap_readability_b01_c01_2b"
    session = SESSION if main else "jread1031-a"
    config_path = f"experiments/configs/{job_id}.toml"
    config = root / config_path
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f'[run]\nname="{job_id}"\n[model]\nid="{MODEL}"\n'
        '[remote]\noutput_root="/content/mindscopex_artifacts"\n',
        encoding="utf-8",
    )
    job = (
        {
            "id": job_id,
            "model_id": MODEL,
            "config": config_path,
            "cycle_index": 7,
            "phase": "mechanism_discovery",
        }
        if main
        else {"id": job_id, "model_id": MODEL, "config": config_path, "batch_index": 1, "chunk": 1}
    )
    plan = {
        "sessions": list(monitor.MAIN_SLOTS) if main else list(monitor.SESSIONS[4:]),
        "adopt_sessions": [],
        "deadline": monitor.DEADLINE.isoformat(),
        "jobs": [job],
    }
    state = {
        "deadline": monitor.DEADLINE.isoformat(),
        "owned_sessions": [session],
        "active_sessions": {session: job_id},
        "jobs": {job_id: {"status": "running", "session": session, "config": config_path}},
        "cpu_analysis_active_job_ids": [],
        "cpu_analysis_waiting_job_ids": [],
    }
    directory = monitor.CAMPAIGNS[scope]
    native = root / "native"
    dump(native / directory / "state.json", state)
    dump(root / "experiments/queues" / (directory + ".json"), plan)
    target = monitor.targets_for(root, native, scope)[0][0]
    cached = {
        "name": session,
        "endpoint": "owned-endpoint",
        "kernel_id": "kernel-123",
        "accelerator": "T4",
        "token": PRIVATE,
        "url": "https://fixture.colab.googleusercontent.com/",
    }
    assignment = {
        "endpoint": "owned-endpoint",
        "accelerator": "T4",
        "runtimeProxyInfo": {"url": cached["url"], "token": PRIVATE},
    }
    return {
        "root": root,
        "native": native,
        "scope": scope,
        "state": state,
        "plan": plan,
        "target": target,
        "cached": cached,
        "assignments": [assignment],
        "session": session,
        "job_id": job_id,
        "config": config,
    }


class Store:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def get(self, session):
        self.calls.append(session)
        assert session in monitor.SESSIONS
        return copy.deepcopy(self.row)


def progress(item, **extra):
    return {
        "stage": "native_OFF" if item["scope"] == "main" else "OFF_behavior",
        "source_run_name": item["job_id"],
        "model_id": MODEL,
        "current_baselines_generated": 12,
        "n_cases": 324,
        "actual_generation_calls": 12,
        "complete": False,
        "failure": None,
        **extra,
    }


def once(item, getter=None, **kwargs):
    return monitor.sample_once(
        item["root"],
        native_root=item["native"],
        store=kwargs.pop("store", Store(item["cached"])),
        fetch=kwargs.pop("fetch", lambda: item["assignments"]),
        getter=getter or (lambda *_: progress(item)),
        clock=lambda: NOW,
        **kwargs,
    )


def rewrite_state(item):
    dump(item["native"] / monitor.CAMPAIGNS[item["scope"]] / "state.json", item["state"])


def test_owned_active_job_observed_but_not_full_and_inputs_unchanged(tmp_path):
    item = fixture(tmp_path)
    before = item["config"].read_bytes()
    result = once(item)
    sample = result["samples"][0]
    assert sample["status"] == "running"
    assert sample["generation_evidence"] is True
    assert sample["count"]["completed"] == 12
    assert sample["FULL_verified"] is False
    assert result["completed_native_proof"] is False
    assert result["remote_runtime_mutated"] is False
    assert result["chat_push"] is False
    assert item["config"].read_bytes() == before
    assert PRIVATE not in json.dumps(result)
    assert "googleusercontent" not in json.dumps(result)


@pytest.mark.parametrize(
    "change", ["foreign_owned", "wrong_model", "wrong_job", "wrong_config", "wrong_slot"]
)
def test_foreign_or_mismatched_targets_never_reach_network(tmp_path, change):
    item = fixture(tmp_path)
    if change == "foreign_owned":
        item["state"]["owned_sessions"].append("foreign-name")
    elif change == "wrong_model":
        item["plan"]["jobs"][0]["model_id"] = monitor.SIZES["9b"]
    elif change == "wrong_job":
        item["state"]["active_sessions"][SESSION] = "../../private"
    elif change == "wrong_config":
        item["config"].write_text('[run]\nname="another"\n', encoding="utf-8")
    else:
        item["state"]["active_sessions"] = {"jfactor1031-b": JOB}
        item["state"]["owned_sessions"] = ["jfactor1031-b"]
        item["state"]["jobs"][JOB]["session"] = "jfactor1031-b"
    rewrite_state(item)
    dump(tmp_path / "experiments/queues" / (monitor.CAMPAIGNS["main"] + ".json"), item["plan"])
    result = once(item, fetch=lambda: pytest.fail("network forbidden"))
    assert not result["samples"]


def test_cpu_analysis_and_unowned_active_are_skipped(tmp_path):
    item = fixture(tmp_path)
    item["state"]["cpu_analysis_active_job_ids"] = [JOB]
    rewrite_state(item)
    assert not once(item, fetch=lambda: pytest.fail("network forbidden"))["samples"]


@pytest.mark.parametrize(
    "stage,calls", [("model_load", 0), ("native_OFF", 0), ("untrusted " + PRIVATE, 1)]
)
def test_loading_zero_generation_and_unknown_stage_are_not_inference_proof(tmp_path, stage, calls):
    item = fixture(tmp_path)
    result = once(
        item,
        getter=lambda *_: progress(
            item, stage=stage, actual_generation_calls=calls, current_baselines_generated=0
        ),
    )
    sample = result["samples"][0]
    assert sample["generation_evidence"] is False
    assert sample["status"] == "loading_or_generation_unproven"
    assert PRIVATE not in json.dumps(result)


def test_reporter_compatible_pilot_off_on_counts(tmp_path):
    item = fixture(tmp_path, scope="aux")
    result = once(
        item,
        getter=lambda *_: {
            "stage": "ON_behavior",
            "completed": 35,
            "total": 64,
            "n_baselines": 35,
            "complete": False,
            "failed": False,
        },
    )
    sample = result["samples"][0]
    assert sample["count"] == {
        "completed": 35,
        "total": 64,
        "actual_generation_calls": None,
        "n_baselines": 35,
    }
    assert sample["status"] == "running"


def test_remote_failure_is_redacted_not_dumped(tmp_path):
    item = fixture(tmp_path)
    result = once(item, getter=lambda *_: progress(item, failure=PRIVATE, failed=True))
    assert result["samples"][0]["failure"] == "remote_failure_recorded"
    assert result["samples"][0]["generation_evidence"] is False
    assert PRIVATE not in json.dumps(result)


def test_complete_progress_does_not_promote_scientific_success(tmp_path):
    item = fixture(tmp_path)
    sample = once(item, getter=lambda *_: progress(item, stage="complete", complete=True))[
        "samples"
    ][0]
    assert sample["status"] == "complete_observed"
    assert sample["FULL_verified"] is False
    assert sample["generation_evidence"] is False


@pytest.mark.parametrize("change", ["endpoint", "url", "gpu"])
def test_assignment_identity_mismatch_blocks_contents_get(tmp_path, change):
    item = fixture(tmp_path)
    if change == "endpoint":
        item["assignments"][0]["endpoint"] = "other-endpoint"
    elif change == "url":
        item["assignments"][0]["runtimeProxyInfo"]["url"] = (
            "https://other.colab.googleusercontent.com/"
        )
    else:
        item["assignments"][0]["accelerator"] = "G4"
    sample = once(item, getter=lambda *_: pytest.fail("contents request forbidden"))["samples"][0]
    assert sample["status"] == "progress_unavailable"
    assert sample["failed"] is None


@pytest.mark.parametrize(
    "url",
    [
        "http://fixture.colab.googleusercontent.com",
        "https://evil.invalid/",
        "https://fixture.colab.googleusercontent.com/?secret=" + PRIVATE,
        "https://user@fixture.colab.googleusercontent.com/",
    ],
)
def test_untrusted_proxy_url_fails_closed_without_secrets(tmp_path, url):
    item = fixture(tmp_path)
    item["cached"]["url"] = url
    result = once(item, getter=lambda *_: pytest.fail("contents request forbidden"))
    assert result["samples"][0]["status"] == "progress_unavailable"
    assert PRIVATE not in json.dumps(result)


def test_actual_colab_dev_proxy_domain_is_allowed_only_with_matching_assignment(tmp_path):
    item = fixture(tmp_path)
    item["cached"]["url"] = "https://fixture.runtime.us-central1.colab.dev/"
    item["assignments"][0]["runtimeProxyInfo"]["url"] = item["cached"]["url"]
    assert once(item)["samples"][0]["generation_evidence"] is True
    item["assignments"][0]["runtimeProxyInfo"]["url"] = "https://other.colab.dev/"
    sample = once(item, getter=lambda *_: pytest.fail("contents get forbidden"))["samples"][0]
    assert sample["status"] == "progress_unavailable"


def test_exceptions_do_not_reveal_http_body_token_url(tmp_path):
    item = fixture(tmp_path)

    def fail(*_):
        raise RuntimeError(PRIVATE + " https://sensitive.invalid")

    result = once(item, getter=fail)
    assert result["samples"][0]["observation_error"] == "redacted_observation_error"
    assert PRIVATE not in json.dumps(result)


def test_active_job_transition_during_get_discards_stale_observation(tmp_path):
    item = fixture(tmp_path)

    def getter(*_):
        item["state"]["active_sessions"] = {}
        rewrite_state(item)
        return progress(item)

    sample = once(item, getter=getter)["samples"][0]
    assert sample["status"] == "progress_unavailable"
    assert sample["observation_error"] == "active_job_changed_during_get"


class Response:
    status_code = 200

    def __init__(self, body, declared=None):
        self.body = body
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    def iter_content(self, chunk_size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_bounded_stream_rejects_large_bodies_and_total_read_timeout():
    with pytest.raises(monitor.SafeError, match="http_body_too_large"):
        monitor.bounded_body(Response(b"12345"), limit=4)
    with pytest.raises(monitor.SafeError, match="http_body_too_large"):
        monitor.bounded_body(Response(b"", declared=5), limit=4)
    ticks = iter([0, 9])
    with pytest.raises(monitor.SafeError, match="http_body_deadline_exceeded"):
        monitor.bounded_body(Response(b"{}"), monotonic=lambda: next(ticks))


def test_assignment_get_reads_existing_token_without_refresh_or_writes(tmp_path):
    token_path = tmp_path / "token.json"
    dump(
        token_path,
        {
            "token": PRIVATE,
            "expiry": (NOW + timedelta(minutes=30)).isoformat(),
            "refresh_token": "MUST_NOT_BE_USED",
        },
    )
    before, calls = token_path.read_bytes(), []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response(b")]}'\n" + json.dumps({"assignments": []}).encode())

    assert (
        monitor.authenticated_assignments(token_path=token_path, clock=lambda: NOW, get=get) == []
    )
    assert token_path.read_bytes() == before
    assert len(calls) == 1
    assert calls[0][0] == "https://colab.research.google.com/tun/m/assignments"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer " + PRIVATE
    assert calls[0][1]["timeout"] == (3, 8)
    assert calls[0][1]["allow_redirects"] is False


@pytest.mark.parametrize("seconds", [-1, 0, 30])
def test_expired_token_never_requests_refresh_login_or_assignment(tmp_path, seconds):
    token_path = tmp_path / "token.json"
    dump(
        token_path,
        {
            "token": PRIVATE,
            "expiry": (NOW + timedelta(seconds=seconds)).isoformat(),
            "refresh_token": "MUST_NOT_BE_USED",
        },
    )
    before = token_path.read_bytes()
    with pytest.raises(monitor.SafeError, match="no_auto_refresh"):
        monitor.authenticated_assignments(
            token_path=token_path,
            clock=lambda: NOW,
            get=lambda *a, **k: pytest.fail("network forbidden"),
        )
    assert token_path.read_bytes() == before


@pytest.mark.parametrize("encoding", ["text", "base64"])
def test_contents_get_is_only_exact_get_and_returns_no_envelope_secrets(
    tmp_path, monkeypatch, encoding
):
    import requests

    item = fixture(tmp_path)
    target = item["target"]
    payload = json.dumps(progress(item))
    content = base64.b64encode(payload.encode()).decode() if encoding == "base64" else payload
    envelope = {
        "name": "progress.json",
        "path": target["contents_path"],
        "type": "file",
        "format": encoding,
        "content": content,
    }
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response(json.dumps(envelope).encode())

    monkeypatch.setattr(requests, "get", get)
    result = monitor.contents_get(item["cached"], target)
    assert result == progress(item)
    assert len(calls) == 1
    assert calls[0][0].endswith("/api/contents/" + target["contents_path"])
    assert calls[0][1]["allow_redirects"] is False
    assert calls[0][1]["timeout"] == (3, 8)
    assert calls[0][1]["stream"] is True


def test_deadline_blocks_all_network_and_stops_plus_five_minutes(tmp_path):
    item = fixture(tmp_path)
    result = monitor.sample_once(
        tmp_path,
        native_root=item["native"],
        clock=lambda: monitor.MONITOR_END,
        fetch=lambda: pytest.fail("network forbidden"),
    )
    assert result["phase"] == "ended"
    assert not result["samples"]


def test_watch_finishes_both_stopped_and_has_unique_lock(tmp_path):
    output = tmp_path / "receipt.json"

    def stopped(*args, **kwargs):
        return {
            "campaign_stop_requested": {"main": True, "aux": True},
            "samples": [],
            "phase": "monitoring",
        }

    monitor.watch(
        tmp_path,
        output=output,
        sample=stopped,
        clock=lambda: NOW,
        sleeper=lambda _: pytest.fail("must stop"),
    )
    assert output.exists()
    with monitor.ProcessLock(output.with_suffix(".watch.lock")):
        with pytest.raises(OSError):
            monitor.watch(tmp_path, output=output, sample=stopped, once=True, clock=lambda: NOW)


def test_watch_uses_sixty_second_cadence_and_only_writes_own_output(tmp_path):
    current = [monitor.MONITOR_END - timedelta(seconds=120)]
    waits = []

    def sleeper(seconds):
        waits.append(seconds)
        current[0] += timedelta(seconds=seconds)

    def sample(*_, **kwargs):
        return {"samples": [], "campaign_stop_requested": {}, "phase": "monitoring"}

    monitor.watch(
        tmp_path,
        output=tmp_path / "receipt.json",
        sample=sample,
        clock=lambda: current[0],
        sleeper=sleeper,
    )
    assert waits == [60, 60]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["receipt.json", "receipt.watch.lock"]

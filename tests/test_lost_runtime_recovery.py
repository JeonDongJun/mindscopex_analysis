from __future__ import annotations

import base64
import copy
import io
import json
import subprocess
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from experiments.runners import artifact_transport
from experiments.runners import lost_runtime_recovery as recovery
from experiments.runners.overnight_research import Supervisor, atomic_json


def jwt(expiry=2000):
    body = base64.urlsafe_b64encode(json.dumps({"exp": expiry}).encode()).decode().rstrip("=")
    return "header." + body + ".signature"


class FakeStore:
    def __init__(self, records):
        self.stream = io.StringIO(json.dumps(records))
        self.writes = 0

    @contextmanager
    def _lock_exclusive(self):
        yield self.stream

    def _write_data(self, stream, content):
        self.writes += 1
        stream.seek(0)
        stream.truncate()
        stream.write(content)

    def records(self):
        self.stream.seek(0)
        return json.load(self.stream)


def cached_records():
    return {
        "owned-c": {
            "name": "owned-c",
            "endpoint": "lost-endpoint",
            "kernel_id": "kernel-C",
            "token": jwt(),
            "url": "https://credential.invalid",
            "running": False,
            "unknown": {"preserve": True},
        },
        "owned-a": {"name": "owned-a", "running": True, "keep_alive_pid": 900},
        "unrelated": {"opaque": [1, 2]},
    }


def checkpoint(*args):
    return {
        "status": recovery.CHECKPOINT_STATUS,
        "completed_attempts": 4,
        "full_verified_success": False,
        "manifest_sha256": "a" * 64,
    }


def retire(store, **overrides):
    options = dict(
        root=Path("."),
        job={"id": "lost"},
        state={"session": "owned-c"},
        store=store,
        now=1000,
        fetch_assignments=lambda: [{"endpoint": "surviving"}],
        probe=lambda _: {"http_status": 404},
        checkpoint_check=checkpoint,
    )
    options.update(overrides)
    return recovery.retire_lost_registration("owned-c", **options)


def test_exact_absent_record_only_is_retired_without_remote_deletion():
    records = cached_records()
    store = FakeStore(records)
    result = retire(store)
    assert result["status"] == "retired_stale_local_registration"
    assert result["remote_runtime_deleted"] is False
    assert result["checkpoint"]["full_verified_success"] is False
    assert result["assignment_get_observations"] == 2
    assert store.writes == 1
    assert store.records() == {k: v for k, v in records.items() if k != "owned-c"}
    assert records["owned-c"]["token"] not in json.dumps(result)
    assert records["owned-c"]["url"] not in json.dumps(result)


@pytest.mark.parametrize("status", [200, 401, 403, 500, True, None])
def test_404_is_necessary_but_other_statuses_never_retire(status):
    store = FakeStore(cached_records())
    assert retire(store, probe=lambda _: {"http_status": status})["status"] == "preserved"
    assert store.writes == 0


@pytest.mark.parametrize(
    "inventories",
    [
        [[{"endpoint": "lost-endpoint"}]],
        [[{"endpoint": "surviving"}], [{"endpoint": "lost-endpoint"}]],
        [[{"endpoint": "surviving"}], [{"endpoint": "surviving"}, {"endpoint": "new"}]],
        [[{"endpoint": "same"}, {"endpoint": "same"}]],
        [[{}]],
        [None],
    ],
)
def test_any_assignment_presence_change_or_malformed_get_preserves(inventories):
    store = FakeStore(cached_records())
    it = iter(inventories)
    assert retire(store, fetch_assignments=lambda: next(it))["status"] == "preserved"
    assert store.writes == 0


def test_get_failure_never_exposes_raw_credentials():
    store = FakeStore(cached_records())

    def fail():
        raise OSError("secret credential.invalid " + jwt())

    result = retire(store, fetch_assignments=fail)
    assert result == {
        "status": "preserved",
        "session": "owned-c",
        "reason_code": "verification_failed_OSError",
    }
    assert store.writes == 0


@pytest.mark.parametrize("token", ["bad-token", jwt(1000), jwt(1029), jwt(True)])
def test_expired_or_unknown_expiry_cannot_retire_even_with_404(token):
    records = cached_records()
    records["owned-c"]["token"] = token
    store = FakeStore(records)
    assert retire(store)["status"] == "preserved"
    assert store.writes == 0


@pytest.mark.parametrize(
    "field,value", [("name", "other"), ("kernel_id", "bad/id"), ("endpoint", ""), ("url", None)]
)
def test_cached_identity_is_required(field, value):
    records = cached_records()
    records["owned-c"][field] = value
    store = FakeStore(records)
    assert retire(store)["status"] == "preserved"
    assert store.writes == 0


def test_cached_record_cas_refuses_late_changes():
    store = FakeStore(cached_records())

    def late_change(candidate):
        records = store.records()
        records["owned-c"]["running"] = True
        store.stream.seek(0)
        store.stream.truncate()
        store.stream.write(json.dumps(records))
        return {"http_status": 404}

    result = retire(store, probe=late_change)
    assert result["reason_code"] == "cached_connection_changed_before_retirement"
    assert store.records()["owned-c"]["running"] is True
    assert store.writes == 0


def test_changed_or_rejected_checkpoint_prevents_any_write():
    for checker in (iter([checkpoint(), {**checkpoint(), "manifest_sha256": "b" * 64}]),):
        store = FakeStore(cached_records())
        result = retire(store, checkpoint_check=lambda *args: next(checker))
        assert result["status"] == "preserved"
        assert store.writes == 0
    store = FakeStore(cached_records())

    def invalid(*args):
        raise recovery.RecoveryRefused("checkpoint_manifest_identity_invalid")

    assert retire(store, checkpoint_check=invalid)["status"] == "preserved"
    assert store.writes == 0


def test_missing_cache_row_never_gets_invented():
    store = FakeStore({"other": {"untouched": True}})
    assert retire(store)["reason_code"] == "cached_exact_session_missing"
    assert store.records() == {"other": {"untouched": True}}
    assert store.writes == 0


def test_cli_adapter_uses_cli_interpreter_and_bounded_stdin_request(monkeypatch, tmp_path):
    monkeypatch.setattr(
        artifact_transport,
        "_kernel_health_command",
        lambda session, timeout: ["/cli/python", "-c", "unused"],
    )
    calls = []

    def command(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(
            argv,
            0,
            json.dumps({"session": "owned-c", "status": "preserved", "reason_code": "safe"}),
            "untrusted token stderr",
        )

    result = recovery.retire_lost_registration_via_cli(
        "owned-c", root=tmp_path, job={"id": "lost"}, state={}, command=command
    )
    assert result["status"] == "preserved"
    argv, options = calls[0]
    assert argv[:2] == ["/cli/python", "-c"]
    assert options["timeout"] == 55
    assert json.loads(options["input"])["root"] == str(tmp_path.resolve())
    assert "untrusted" not in json.dumps(result)


@pytest.mark.parametrize(
    "reply,rc",
    [
        ("not JSON", 0),
        ("[]", 0),
        ('{"session":"other","status":"preserved"}', 0),
        ('{"session":"owned-c","status":"succeeded"}', 0),
        ("secret error", 1),
    ],
)
def test_cli_adapter_failure_is_sanitized(monkeypatch, tmp_path, reply, rc):
    monkeypatch.setattr(artifact_transport, "_kernel_health_command", lambda *args: ["/cli/python"])
    result = recovery.retire_lost_registration_via_cli(
        "owned-c",
        root=tmp_path,
        job={},
        state={},
        command=lambda *args, **kwargs: subprocess.CompletedProcess(args, rc, reply, "secret"),
    )
    assert result["status"] == "preserved"
    assert "secret" not in json.dumps(result)


def supervisor(tmp_path):
    (tmp_path / "screen.toml").write_text('[run]\nname="screen"\njob="sae_causal_screen"\n')
    plan = {
        "deadline": "2026-10-06T23:00:00+09:00",
        "session_prefix": "owned",
        "sessions": ["owned-a", "owned-b", "owned-c"],
        "remote_health_probes": True,
        "jobs": [{"id": "screen", "config": "screen.toml"}],
    }
    atomic_json(tmp_path / "queue.json", plan)
    current = Supervisor(tmp_path / "queue.json", tmp_path / "state.json", tmp_path)
    current.state["owned_sessions"] = list(plan["sessions"])
    return current


def test_busy_preflight_precedes_any_launcher_or_session_stop(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    current.state["jobs"]["screen"].update(status="running", session="owned-a", pid=123)
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda session, **kwargs: {
            "health_code": "remote_busy" if session == "owned-b" else "remote_idle"
        },
    )
    monkeypatch.setattr(
        current, "stop_recorded_launcher", lambda *args: pytest.fail("launcher stop")
    )
    monkeypatch.setattr(current, "stop_session", lambda *args: pytest.fail("session stop"))
    with pytest.raises(RuntimeError, match="BUSY"):
        current.recover()
    assert current.state["jobs"]["screen"]["status"] == "running"


def test_unknown_unprotected_kernel_precedes_any_stop(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda session, **kwargs: {"health_code": "remote_unknown"},
    )
    monkeypatch.setattr(
        current, "stop_recorded_launcher", lambda *args: pytest.fail("launcher stop")
    )
    monkeypatch.setattr(current, "stop_session", lambda *args: pytest.fail("session stop"))
    with pytest.raises(RuntimeError, match="unverified"):
        current.recover()


def test_idle_completed_runtime_is_preserved_and_collected_not_stopped(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    run = tmp_path / "results/runs/source"
    run.mkdir(parents=True)
    atomic_json(run / "collection_status.json", {"compute_status": "validated_complete"})
    current.state["jobs"]["screen"].update(
        status="collecting", session="owned-a", run_dir=str(run), attempts=1
    )
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda *args, **kwargs: {"health_code": "remote_idle"},
    )
    monkeypatch.setattr(current, "stop_recorded_launcher", lambda *args: None)
    monkeypatch.setattr(current, "stop_session", lambda *args: pytest.fail("session stop"))
    calls = []
    monkeypatch.setattr(current, "collect", lambda session, job: calls.append((session, job["id"])))
    current.recover()
    assert calls == [("owned-a", "screen")]


def test_refused_absence_preserves_quarantine_and_surviving_collector(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    current.state["jobs"]["screen"].update(status="awaiting_collection", session="owned-c")
    current.state["protected_sessions"] = {"owned-c": "screen"}
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda session, **kwargs: {
            "health_code": "remote_idle" if session != "owned-c" else "http_error_404"
        },
    )
    monkeypatch.setattr(
        recovery,
        "retire_lost_registration_via_cli",
        lambda *args, **kwargs: {"status": "preserved", "reason_code": "safe"},
    )
    monkeypatch.setattr(
        current, "stop_recorded_launcher", lambda *args: pytest.fail("collector stop")
    )
    monkeypatch.setattr(current, "stop_session", lambda *args: pytest.fail("session stop"))
    current.recover()
    assert current.state["protected_sessions"] == {"owned-c": "screen"}
    assert current.state["jobs"]["screen"]["status"] == "awaiting_collection"


def test_verified_absence_is_failure_not_success_and_missing_restart_is_safe(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    state = current.state["jobs"]["screen"]
    state.update(status="awaiting_collection", session="owned-c")
    current.state["protected_sessions"] = {"owned-c": "screen"}
    healthy = {"owned-a": "remote_idle", "owned-b": "remote_idle", "owned-c": "http_error_404"}
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda session, **kwargs: {"health_code": healthy[session]},
    )
    evidence = {
        "status": "retired_stale_local_registration",
        "session": "owned-c",
        "checkpoint": checkpoint(),
        "remote_runtime_deleted": False,
    }
    monkeypatch.setattr(
        recovery,
        "retire_lost_registration_via_cli",
        lambda *args, **kwargs: copy.deepcopy(evidence),
    )
    monkeypatch.setattr(
        current, "stop_recorded_launcher", lambda *args: pytest.fail("launcher stop")
    )
    monkeypatch.setattr(current, "stop_session", lambda *args: pytest.fail("session stop"))
    current.recover()
    assert state["status"] == "failed"
    assert state["failure_kind"] == "artifact_collection_runtime_lost"
    assert state["full_verified_success"] is False
    assert state["scientific_checkpoint"]["completed_attempts"] == 4
    assert current.state["protected_sessions"] == {}
    healthy["owned-c"] = "local_session_missing"
    current.recover()
    assert state["status"] == "failed"


def test_local_missing_without_recorded_retirement_refuses(tmp_path, monkeypatch):
    current = supervisor(tmp_path)
    monkeypatch.setattr(
        artifact_transport,
        "probe_existing_kernel",
        lambda *args, **kwargs: {"health_code": "local_session_missing"},
    )
    with pytest.raises(RuntimeError, match="unverified"):
        current.recover()


@pytest.mark.parametrize("manifest", [None, [], {}, {"schema_version": True}])
def test_missing_unknown_or_wrong_type_checkpoint_manifest_refuses(tmp_path, manifest):
    directory = tmp_path / "results/analysis/greedy_20261006/checkpoint_recoveries/lost"
    directory.mkdir(parents=True)
    (directory / "recovery_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(recovery.RecoveryRefused):
        recovery.preserved_checkpoint(tmp_path, {"id": "lost"}, {"session": "owned-c"}, "owned-c")


def budget_fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    payloads = {
        "baselines.json": [{"case_id": "a"}],
        "responses.json": [],
        "progress.json": {"stage": "complete", "completed": 1, "total": 1},
        "summary.json": {},
        "runtime.json": {},
        "config_snapshot.json": {},
        "artifact_manifest.json": {"job_returncode": 0},
    }
    files = {}
    with zipfile.ZipFile(tmp_path / "artifacts.zip", "w") as archive:
        for name, payload in payloads.items():
            raw = json.dumps(payload).encode()
            (artifacts / name).write_bytes(raw)
            archive.writestr(name, raw)
            files[name] = {"sha256": recovery.sha256(raw), "size": len(raw)}
    raw = (tmp_path / "artifacts.zip").read_bytes()
    receipt = {
        "scope": "full",
        "archive_sha256": recovery.sha256(raw),
        "archive_bytes": len(raw),
        "remote_file_manifest_available": True,
        "not_collected_from_full_manifest": [],
        "json_files": files,
        "baseline_rows": 1,
        "intervention_rows": 0,
    }
    execution = {
        "returncode": 0,
        "done_marker_seen": True,
        "failure_codes": [],
        "archive_sha256": recovery.sha256(raw),
    }
    atomic_json(tmp_path / "collection_receipt.json", receipt)
    atomic_json(
        tmp_path / "collection_status.json",
        {"status": "collected", "compute_status": "validated_complete"},
    )
    atomic_json(tmp_path / "exec_status.json", execution)
    return tuple(payloads)


def test_predecessor_full_zip_receipt_is_required_and_readonly(tmp_path):
    required = budget_fixture(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    payload, receipt = recovery.verified_budget_source(tmp_path, required)
    assert len(payload["baselines.json"]) == 1
    assert receipt["scope"] == "full"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


@pytest.mark.parametrize(
    "filename,field,value",
    [
        ("collection_receipt.json", "scope", "critical"),
        ("collection_receipt.json", "remote_file_manifest_available", False),
        ("collection_receipt.json", "baseline_rows", True),
        ("collection_receipt.json", "archive_sha256", "0" * 64),
        ("exec_status.json", "returncode", False),
        ("exec_status.json", "returncode", -15),
        ("collection_status.json", "compute_status", "complete"),
    ],
)
def test_partial_or_forged_predecessor_evidence_refuses(tmp_path, filename, field, value):
    required = budget_fixture(tmp_path)
    payload = json.loads((tmp_path / filename).read_bytes())
    payload[field] = value
    atomic_json(tmp_path / filename, payload)
    with pytest.raises(recovery.RecoveryRefused):
        recovery.verified_budget_source(tmp_path, required)


def test_changed_unpacked_critical_file_cannot_replace_predecessor_zip(tmp_path):
    required = budget_fixture(tmp_path)
    atomic_json(tmp_path / "artifacts/baselines.json", [])
    with pytest.raises(recovery.RecoveryRefused, match="critical_file_unverified"):
        recovery.verified_budget_source(tmp_path, required)

"""All recovery checks use fabricated stores; no Colab mutation or network."""

import copy
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import runtime_factorial_recovery_20261031 as recovery

NAME = "jfactor1031-a"


def state():
    return {"owned_sessions": [NAME], "active_sessions": {},
            "protected_sessions": {}, "jobs": {}}


def record():
    return {"name": NAME, "endpoint": "fixture-endpoint", "kernel_id": "fixture-kernel",
            "token": "fixture-token", "url": "fixture-url", "running": None,
            "unknown": {"preserve": True}}


def health():
    return {"source": "jupyter_rest", "health_code": "remote_kernel_missing",
            "http_status": 404, "local_running": False}


class Store:
    def __init__(self, records):
        self.records = copy.deepcopy(records)
        self.writes = 0

    def get(self, name):
        return copy.deepcopy(self.records.get(name))

    @contextmanager
    def _lock_exclusive(self):
        yield io.StringIO(json.dumps(self.records))

    def _write_data(self, stream, content):
        self.records = json.loads(content)
        self.writes += 1


def run(tmp_path, *, apply=True, store=None, fetch=None, probe=None):
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state()))
    return recovery.retire_idle_registration(
        NAME, path, apply=apply, store=store or Store({NAME: record()}),
        fetch_assignments=fetch or (lambda: []),
        probe=probe or (lambda name, timeout: health()),
    )


def test_four_exact_names_only():
    assert recovery.OWNED == {"jfactor1031-a", "jfactor1031-b",
                             "jfactor1031-c", "jfactor1031-d"}
    with pytest.raises(ValueError):
        recovery.assert_owned_idle({**state(), "owned_sessions": ["jweek1024-a"]},
                                   "jweek1024-a")


def test_local_retirement_preserves_all_foreign_and_unknown_fields(tmp_path):
    foreign = {"name": "foreign", "running": True, "unknown": ["preserve"]}
    store = Store({NAME: record(), "foreign": foreign})
    result = run(tmp_path, store=store)
    assert store.records == {"foreign": foreign}
    assert store.writes == 1
    assert result["status"] == "retired_stale_local_registration"
    assert result["remote_runtime_mutated"] is False
    assert "fixture" not in json.dumps(result)


def test_no_apply_proves_without_writing(tmp_path):
    store = Store({NAME: record()})
    assert run(tmp_path, apply=False, store=store)["status"] == "verified_no_write"
    assert store.writes == 0
    assert store.records[NAME] == record()


@pytest.mark.parametrize("field", ("active_sessions", "protected_sessions", "analysis_waiting"))
def test_in_memory_ownership_guards(field):
    with pytest.raises(ValueError):
        recovery.assert_owned_idle({**state(), field: {NAME: "job"}}, NAME)


@pytest.mark.parametrize("status", sorted(recovery.BLOCKING))
def test_every_active_or_uncollected_status_is_preserved(status):
    s = state()
    s["jobs"] = {"job": {"session": NAME, "status": status}}
    with pytest.raises(ValueError):
        recovery.assert_owned_idle(s, NAME)


@pytest.mark.parametrize("key,value", [
    ("source", "cache"), ("health_code", "remote_busy"), ("health_code", "probe_unavailable"),
    ("http_status", 401), ("http_status", True), ("local_running", True),
    ("local_running", None),
])
def test_nonproof_health_preserves_cache(tmp_path, key, value):
    store = Store({NAME: record()})
    with pytest.raises(ValueError):
        run(tmp_path, store=store, probe=lambda name, timeout: {**health(), key: value})
    assert store.writes == 0


@pytest.mark.parametrize("first,second", [
    ([{"endpoint": "fixture-endpoint"}], []),
    ([], [{"endpoint": "fixture-endpoint"}]),
    ([{"endpoint": "unrelated"}], []),
    ([{"endpoint": "same"}, {"endpoint": "same"}], []),
    ([{"missing_endpoint": True}], []),
])
def test_assignment_presence_or_changed_inventory_refuses(first, second):
    with pytest.raises(ValueError):
        recovery.verify_absence(record(), first, second, health())


def test_busy_local_process_refuses():
    with pytest.raises(ValueError):
        recovery.verify_absence({**record(), "running": {"pid": 42}}, [], [], health())


def test_changed_connection_during_proof_refuses_write(tmp_path):
    store = Store({NAME: record()})

    def probe(name, timeout):
        store.records[NAME]["kernel_id"] = "different"
        return health()

    with pytest.raises(ValueError):
        run(tmp_path, store=store, probe=probe)
    assert store.writes == 0


def test_new_ownership_activity_before_cas_refuses_write(tmp_path):
    path = tmp_path / "state.json"
    store = Store({NAME: record()})

    def probe(name, timeout):
        updated = state()
        updated["active_sessions"][NAME] = "new-job"
        path.write_text(json.dumps(updated))
        return health()

    with pytest.raises(ValueError):
        run(tmp_path, store=store, probe=probe)
    assert store.writes == 0


def test_adapter_filters_extra_reply_fields(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "_kernel_health_command",
                        lambda *args: ["fixture-python"])
    bad = {"session": NAME, "status": "already_local_missing",
           "remote_runtime_mutated": False, "token": "must-not-escape"}
    result = recovery.recover_via_cli(NAME, "state.json", command=lambda *args, **kwargs:
                                     SimpleNamespace(returncode=0, stdout=json.dumps(bad)))
    assert result["status"] == "preserved"
    assert "must-not-escape" not in json.dumps(result)


def test_adapter_accepts_exact_safe_retirement(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "_kernel_health_command",
                        lambda *args: ["fixture-python"])
    reply = {"session": NAME, "status": "retired_stale_local_registration",
             "remote_runtime_mutated": False, "assignment_absence_reads": 2,
             "exact_kernel_http_status": 404, "endpoint_sha256": "a" * 64}
    result = recovery.recover_via_cli(NAME, "state.json", command=lambda *args, **kwargs:
                                     SimpleNamespace(returncode=0, stdout=json.dumps(reply)))
    assert result == reply


def test_foreign_name_never_invokes_adapter():
    with pytest.raises(ValueError):
        recovery.recover_via_cli("foreign", "state.json")


class DispatchBase:
    def session_dispatchable(self, session):
        self.base_calls += 1
        return True


class Supervisor(recovery.IdleRuntimeRecoveryMixin, DispatchBase):
    def __init__(self):
        self.plan = {"sessions": sorted(recovery.OWNED)}
        self.active = {}
        self.analysis_waiting = {}
        self.state = state()
        self.state["session_retry_at"] = {}
        self.state_path = Path("fixture-state.json")
        self.base_calls = 0
        self.events = []
        self.backoff = []
        self.save_result = None

    def save(self):
        return self.save_result

    def event(self, name, **kwargs):
        self.events.append((name, kwargs))

    def session_backoff(self, session, reason):
        self.backoff.append((session, reason))


def test_mixin_recovers_only_idle_missing_kernel(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k: health())
    calls = []

    def recover(name, path):
        calls.append((name, path))
        return {"session": name, "status": "retired_stale_local_registration",
                "remote_runtime_mutated": False}

    monkeypatch.setattr(recovery, "recover_via_cli", recover)
    supervisor = Supervisor()
    assert supervisor.session_dispatchable(NAME)
    assert calls == [(NAME, supervisor.state_path)]
    assert supervisor.state["idle_runtime_recovery"][NAME]["attempts"] == 1
    assert supervisor.base_calls == 1


@pytest.mark.parametrize("field", ("active", "analysis_waiting"))
def test_mixin_never_probes_live_local_work(monkeypatch, field):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k:
                        pytest.fail("live work must not be probed or retired"))
    supervisor = Supervisor()
    getattr(supervisor, field)[NAME] = "live-work"
    assert supervisor.session_dispatchable(NAME) is False
    assert supervisor.base_calls == 0


def test_mixin_refused_absence_backs_off_without_dispatch(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k: health())
    monkeypatch.setattr(recovery, "recover_via_cli", lambda *a, **k:
                        {"session": NAME, "status": "preserved",
                         "remote_runtime_mutated": False})
    supervisor = Supervisor()
    assert supervisor.session_dispatchable(NAME) is False
    assert supervisor.base_calls == 0
    assert supervisor.backoff[-1][1] == "idle_runtime_absence_not_proven"


def test_mixin_attempt_budget_is_bounded(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k: health())
    supervisor = Supervisor()
    supervisor.state["idle_runtime_recovery"] = {
        NAME: {"attempts": recovery.MAX_RECOVERY_ATTEMPTS}
    }
    assert supervisor.session_dispatchable(NAME) is False
    assert supervisor.base_calls == 0
    assert supervisor.backoff[-1][1] == "bounded_idle_runtime_recovery_exhausted"


def test_mixin_failed_save_blocks_cache_mutation(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k: health())
    monkeypatch.setattr(recovery, "recover_via_cli", lambda *a, **k:
                        pytest.fail("save failure must prevent cache mutation"))
    supervisor = Supervisor()
    supervisor.save_result = False
    assert supervisor.session_dispatchable(NAME) is False


def protected_state():
    value = state()
    value["protected_sessions"][NAME] = "fixture-job"
    value["jobs"]["fixture-job"] = {
        "session": NAME, "status": "awaiting_collection", "pid": None,
        "run_dir": "fixture-run", "attempts": 1,
    }
    return value


def protected_run(tmp_path, *, store=None, fetch=None, probe=None):
    path = tmp_path / "protected-state.json"
    if not path.exists():
        path.write_text(json.dumps(protected_state()))
    return recovery.retire_idle_registration(
        NAME, path, apply=True, store=store or Store({NAME: record()}),
        fetch_assignments=fetch or (lambda: []),
        probe=probe or (lambda name, timeout: health()), protected_job_id="fixture-job",
    )


def test_protected_lost_runtime_has_durable_proof_before_cache_cas(tmp_path):
    class CheckedStore(Store):
        def _write_data(self, stream, content):
            path = recovery.receipt_path(tmp_path / "protected-state.json", NAME, "fixture-job")
            assert path.is_file()
            proof = json.loads(path.read_bytes())
            assert proof["full_verified_success"] is False
            super()._write_data(stream, content)

    store = CheckedStore({NAME: record()})
    result = protected_run(tmp_path, store=store)
    assert result["status"] == "retired_stale_local_registration"
    assert result["job_id"] == "fixture-job"
    assert store.records == {}
    assert json.loads((tmp_path / "protected-state.json").read_bytes()) == protected_state()
    assert Path(result["absence_receipt"]).is_file()
    assert "fixture-token" not in Path(result["absence_receipt"]).read_text()


def test_cache_cas_then_controller_crash_resumes_from_prior_proof(tmp_path):
    store = Store({NAME: record()})
    first = protected_run(tmp_path, store=store)
    assert store.records == {}
    second = protected_run(tmp_path, store=store,
                           fetch=lambda: pytest.fail("must reuse prior verified absence proof"))
    assert second == first


def test_missing_protected_cache_without_prior_proof_is_not_loss_evidence(tmp_path):
    with pytest.raises(FileNotFoundError):
        protected_run(tmp_path, store=Store({}))


def test_changed_protected_job_cannot_reuse_previous_receipt(tmp_path):
    store = Store({NAME: record()})
    protected_run(tmp_path, store=store)
    path = tmp_path / "protected-state.json"
    updated = protected_state()
    updated["jobs"]["fixture-job"]["attempts"] = 2
    path.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="receipt_invalid"):
        protected_run(tmp_path, store=store)


def test_protected_runtime_with_surviving_local_pid_never_retires(tmp_path):
    path = tmp_path / "protected-state.json"
    updated = protected_state()
    updated["jobs"]["fixture-job"]["pid"] = os.getpid()
    path.write_text(json.dumps(updated))
    with pytest.raises(ValueError):
        protected_run(tmp_path)


def test_absence_receipt_write_failure_prevents_cache_deletion(tmp_path, monkeypatch):
    from experiments.runners import overnight_research

    store = Store({NAME: record()})

    def fail(*args, **kwargs):
        raise OSError("fixture")

    monkeypatch.setattr(overnight_research, "atomic_json", fail)
    with pytest.raises(OSError):
        protected_run(tmp_path, store=store)
    assert NAME in store.records
    assert store.writes == 0


def test_protected_loss_does_not_infer_output_success(tmp_path):
    result = protected_run(tmp_path)
    proof = json.loads(Path(result["absence_receipt"]).read_bytes())
    assert proof["full_verified_success"] is False
    assert proof["remote_runtime_mutated"] is False
    assert proof["assignment_absence_reads"] == 2
    assert proof["exact_kernel_http_status"] == 404


def test_protected_adapter_validates_job_and_receipt_path(monkeypatch, tmp_path):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "_kernel_health_command",
                        lambda *args: ["fixture-python"])
    path = tmp_path / "state.json"
    reply = {
        "session": NAME, "status": "retired_stale_local_registration",
        "remote_runtime_mutated": False, "assignment_absence_reads": 2,
        "exact_kernel_http_status": 404, "endpoint_sha256": "a" * 64,
        "job_id": "fixture-job",
        "absence_receipt": str(recovery.receipt_path(path, NAME, "fixture-job")),
        "absence_receipt_sha256": "b" * 64,
    }
    result = recovery.recover_via_cli(
        NAME, path, protected_job_id="fixture-job", command=lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout=json.dumps(reply)),
    )
    assert result == reply
    reply["job_id"] = "different-job"
    result = recovery.recover_via_cli(
        NAME, path, protected_job_id="fixture-job", command=lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout=json.dumps(reply)),
    )
    assert result["status"] == "preserved"


def protected_supervisor():
    supervisor = Supervisor()
    supervisor.state = protected_state()
    supervisor.state["session_retry_at"] = {}
    supervisor.state["unavailable_sessions"] = [NAME]
    supervisor.plan["jobs"] = [{"id": "fixture-job", "analysis": []}]
    supervisor.local_full_analysis_ready = lambda *args: None
    return supervisor


def test_mixin_protected_loss_marks_missing_not_success(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *args, **kw: health())
    result = {"session": NAME, "job_id": "fixture-job",
              "status": "retired_stale_local_registration", "remote_runtime_mutated": False}
    monkeypatch.setattr(recovery, "recover_via_cli", lambda *args, **kw: result)
    supervisor = protected_supervisor()
    supervisor.retire_proven_lost_protected()
    row = supervisor.state["jobs"]["fixture-job"]
    assert row["status"] == "failed"
    assert row["full_verified_success"] is False
    assert row["scientific_result_missing"] is True
    assert row["old_compute_will_not_be_reexecuted"] is True
    assert NAME not in supervisor.state["protected_sessions"]
    assert NAME not in supervisor.state["unavailable_sessions"]


@pytest.mark.parametrize("code", ("remote_busy", "remote_auth_rejected", "probe_unavailable"))
def test_mixin_protected_unknown_or_busy_never_drops_output(monkeypatch, code):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *args, **kw:
                        {"health_code": code})
    monkeypatch.setattr(recovery, "recover_via_cli", lambda *args, **kw:
                        pytest.fail("no absence proof may be requested"))
    supervisor = protected_supervisor()
    supervisor.retire_proven_lost_protected()
    assert supervisor.state["jobs"]["fixture-job"]["status"] == "awaiting_collection"
    assert NAME in supervisor.state["protected_sessions"]


def test_local_full_archive_goes_to_cpu_audit_before_loss(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *args, **kw: health())
    monkeypatch.setattr(recovery, "recover_via_cli", lambda *args, **kw:
                        pytest.fail("FULL local archives must not be declared lost"))
    supervisor = protected_supervisor()
    supervisor.plan["jobs"][0]["analysis"] = [{"argv": ["fixture-audit"]}]
    supervisor.local_full_analysis_ready = lambda *args: {"scope": "FULL_transport"}
    queued = []
    supervisor.queue_analysis = queued.append
    supervisor.retire_proven_lost_protected()
    assert len(queued) == 1
    assert queued[0].session == NAME
    assert supervisor.state["jobs"]["fixture-job"]["status"] == "awaiting_collection"


def known_failed_supervisor(tmp_path, monkeypatch):
    from experiments.runners import artifact_transport
    from scripts import reload_factorial_stream_at_idle_20261031 as handoff

    supervisor = Supervisor()
    supervisor.root = tmp_path
    supervisor.state_path = tmp_path / "native/state.json"
    session, job_id = "jfactor1031-d", handoff.KNOWN_C01_JOB
    supervisor.state = {
        "owned_sessions": [session], "active_sessions": {},
        "protected_sessions": {session: job_id},
        "jobs": {job_id: {"session": session, "status": "failed", "pid": None,
                          "run_dir": str(tmp_path / "results/runs" / job_id)}},
    }
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k:
                        {"health_code": "remote_idle", "source": "jupyter_rest",
                         "local_running": False})
    monkeypatch.setattr(handoff, "known_c01_packaging_failure", lambda *a, **k:
                        {"scientific_success": False, "FULL_transport_verified": True,
                         "archive_sha256": "a" * 64})
    return supervisor, session, job_id


def test_known_failed_compute_release_keeps_original_failure_and_gpu(tmp_path, monkeypatch):
    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)
    supervisor.release_known_failed_compute()
    assert session not in supervisor.state["protected_sessions"]
    assert supervisor.state["jobs"][job_id]["status"] == "failed"
    record = supervisor.state["known_compute_failure_releases"][job_id]
    receipt = json.loads(Path(record["receipt"]).read_bytes())
    assert receipt["scientific_success"] is False
    assert receipt["GPU_reexecuted"] is False
    assert receipt["remote_runtime_mutated"] is False
    assert receipt["evidence"]["FULL_transport_verified"] is True


def test_known_compute_failure_receipt_write_failure_preserves_protection(tmp_path, monkeypatch):
    from experiments.runners import overnight_research

    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)

    def fail(*args):
        raise OSError("fixture")

    monkeypatch.setattr(overnight_research, "atomic_json", fail)
    supervisor.release_known_failed_compute()
    assert supervisor.state["protected_sessions"][session] == job_id
    assert supervisor.state["jobs"][job_id]["status"] == "failed"


@pytest.mark.parametrize("failure", ["return_false", "raise"])
def test_failed_release_state_save_restores_protection(tmp_path, monkeypatch, failure):
    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)

    def save():
        if failure == "raise":
            raise OSError("fixture")
        return False

    supervisor.save = save
    supervisor.release_known_failed_compute()
    assert supervisor.state["protected_sessions"][session] == job_id
    assert not supervisor.state["known_compute_failure_releases"]


def test_known_failed_compute_still_rejects_busy_kernel(tmp_path, monkeypatch):
    from experiments.runners import artifact_transport

    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k:
                        {"health_code": "remote_busy", "source": "jupyter_rest",
                         "local_running": True})
    supervisor.release_known_failed_compute()
    assert supervisor.state["protected_sessions"][session] == job_id


def test_known_failed_compute_still_rejects_surviving_collector_pid(tmp_path, monkeypatch):
    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)
    supervisor.state["jobs"][job_id]["pid"] = os.getpid()
    supervisor.release_known_failed_compute()
    assert supervisor.state["protected_sessions"][session] == job_id


def test_unrecognized_failed_compute_keeps_protection(tmp_path, monkeypatch):
    from scripts import reload_factorial_stream_at_idle_20261031 as handoff

    supervisor, session, job_id = known_failed_supervisor(tmp_path, monkeypatch)

    def refuse(*args):
        raise ValueError("not_the_pinned_failure")

    monkeypatch.setattr(handoff, "known_c01_packaging_failure", refuse)
    supervisor.release_known_failed_compute()
    assert supervisor.state["protected_sessions"][session] == job_id

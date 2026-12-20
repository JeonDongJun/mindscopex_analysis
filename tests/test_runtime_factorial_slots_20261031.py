"""Model-bound scheduling and transport flags; no network or GPU allocation."""

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import runtime_factorial_slots_20261031 as slots

ROOT = Path("/fixture/repo")


@pytest.fixture(autouse=True)
def no_network_or_real_allocation(monkeypatch):
    from experiments.runners import artifact_transport

    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **k:
                        {"health_code": "remote_idle", "local_running": False})
    monkeypatch.setattr(slots, "cached_session_metadata", lambda name, **kwargs:
                        {"session": name, "cached": True, "gpu": slots.SLOT_GPU[name],
                         "local_running": False})


def job(session, suffix="c00"):
    model = slots.SLOT_MODELS[session]
    size = model.split("-")[-1].lower()
    return {"id": f"fixture-{suffix}-{size}", "model_id": model,
            "config": f"experiments/configs/fixture-{suffix}-{size}.toml"}


def argv(session, value=None):
    value = value or job(session)
    return ["fixture-python", str(ROOT / "experiments/runners/launch_colab.py"),
            str(ROOT / value["config"]), "--session", session, "--keep"]


@pytest.mark.parametrize("session", sorted(slots.SLOT_MODELS))
def test_exact_model_slot_gpu_flags_without_mutating_input(session):
    value = job(session)
    args = argv(session)
    old = copy.deepcopy((value, args))
    actual = slots.launch_gpu_override(args, root=ROOT, session=session, job=value, phase="launch")
    assert actual[-2:] == ["--gpu", "T4" if session.endswith("-d") else "G4"]
    assert (value, args) == old


@pytest.mark.parametrize("phase", ["collect", "analysis"])
def test_collection_and_analysis_get_no_gpu_flags(phase):
    session = "jfactor1031-d"
    args = (["python", "launch_colab.py", "--collect-only", "/fixture/run", "--session", session]
            if phase == "collect" else ["python", "audit.py", "--run", "fixture"])
    assert slots.launch_gpu_override(args, root=ROOT, session=session,
                                     job=job(session), phase=phase) == args


def test_foreign_session_or_wrong_model_never_launches():
    with pytest.raises(ValueError):
        slots.assert_slot_job("foreign", job("jfactor1031-d"))
    with pytest.raises(ValueError):
        slots.assert_slot_job("jfactor1031-a", job("jfactor1031-d"))


@pytest.mark.parametrize("flags", [["--gpu", "G4"], ["--gpu=T4"], ["-g", "T4"],
                                   ["--gpu", "T4", "--gpu", "T4"], ["--gpu"]])
def test_ambiguous_or_conflicting_existing_hardware_flags_refused(flags):
    session = "jfactor1031-d"
    with pytest.raises(ValueError):
        slots.launch_gpu_override(argv(session) + flags, root=ROOT, session=session,
                                  job=job(session), phase="launch")


def test_existing_exact_override_is_idempotent():
    session = "jfactor1031-d"
    args = argv(session) + ["--gpu", "T4"]
    assert slots.launch_gpu_override(args, root=ROOT, session=session,
                                     job=job(session), phase="launch") == args


@pytest.mark.parametrize("change", ["wrong_script", "wrong_config", "wrong_session",
                                   "collect_disguised", "duplicate_session"])
def test_only_exact_normal_launcher_argv_is_overridden(change):
    session = "jfactor1031-d"
    args = argv(session)
    if change == "wrong_script":
        args[1] = "foreign.py"
    elif change == "wrong_config":
        args[2] = "different.toml"
    elif change == "wrong_session":
        args[4] = "foreign-session"
    elif change == "collect_disguised":
        args.append("--collect-only")
    else:
        args += ["--session", session]
    with pytest.raises(ValueError):
        slots.launch_gpu_override(args, root=ROOT, session=session,
                                  job=job(session), phase="launch")


class Base:
    def ready_jobs(self):
        return list(self.queue)

    def session_dispatchable(self, session):
        self.probed.append(session)
        return session not in self.blocked

    def launch(self, session, value):
        self.launched.append((session, value))

    def spawn(self, session, value, args, phase, timeout, **kwargs):
        self.spawned.append((session, value, args, phase, timeout, kwargs))


class Supervisor(slots.FactorialModelSlotMixin, Base):
    def __init__(self):
        self.root = ROOT
        self.plan = {"sessions": list(slots.SLOT_MODELS)}
        self.queue = [job(session) for session in slots.SLOT_MODELS]
        self.blocked = set()
        self.probed = []
        self.launched = []
        self.spawned = []
        self.events = []
        self.active = {}
        self.analysis_waiting = {}
        self.state = {
            "owned_sessions": list(slots.SLOT_MODELS), "protected_sessions": {},
            "jobs": {item["id"]: {"attempts": 0, "status": "pending"} for item in self.queue},
        }
        self.commands = []
        self.backoffs = []
        self.save_result = None

    def event(self, name, **fields):
        self.events.append((name, fields))

    def save(self):
        return self.save_result

    def reserve(self, session):
        if session not in self.state["owned_sessions"]:
            self.state["owned_sessions"].append(session)

    def command(self, args, timeout):
        self.commands.append((args, timeout))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def session_backoff(self, session, reason):
        self.backoffs.append((session, reason))


def dispatch(supervisor):
    ready = supervisor.ready_jobs()
    for session in supervisor.plan["sessions"]:
        if not ready:
            break
        if supervisor.session_dispatchable(session):
            supervisor.launch(session, ready.pop(0))
    return ready


def test_blocked_large_models_do_not_block_healthy_2b_in_t4_slot():
    supervisor = Supervisor()
    supervisor.blocked = {"jfactor1031-a", "jfactor1031-b", "jfactor1031-c"}
    before = copy.deepcopy(supervisor.queue)
    remaining = dispatch(supervisor)
    assert supervisor.launched == [("jfactor1031-d", job("jfactor1031-d"))]
    assert len(remaining) == 3
    assert supervisor.queue == before


def test_ready_2b_is_not_dispatched_to_empty_large_model_slot():
    supervisor = Supervisor()
    supervisor.queue = [job("jfactor1031-d")]
    dispatch(supervisor)
    assert supervisor.probed == ["jfactor1031-d"]
    assert supervisor.launched == [("jfactor1031-d", job("jfactor1031-d"))]


def test_every_slot_takes_its_own_model_even_with_reverse_queue_order():
    supervisor = Supervisor()
    supervisor.queue.reverse()
    dispatch(supervisor)
    assert [(session, value["model_id"]) for session, value in supervisor.launched] == [
        (session, model) for session, model in slots.SLOT_MODELS.items()
    ]


def test_own_model_second_batch_can_run_while_other_model_first_batch_waits():
    supervisor = Supervisor()
    supervisor.blocked = {"jfactor1031-a", "jfactor1031-b", "jfactor1031-c"}
    supervisor.queue = [job("jfactor1031-a"), job("jfactor1031-d", "c01")]
    dispatch(supervisor)
    assert supervisor.launched == [("jfactor1031-d", job("jfactor1031-d", "c01"))]


def test_no_slot_probe_when_no_bound_model_is_ready():
    supervisor = Supervisor()
    supervisor.queue = []
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-a") is False
    assert supervisor.probed == []


def test_wrong_slot_direct_launch_is_refused_before_base():
    supervisor = Supervisor()
    with pytest.raises(ValueError):
        supervisor.launch("jfactor1031-a", job("jfactor1031-d"))
    assert supervisor.launched == []


def test_spawn_overrides_launch_and_forwards_collection_unchanged():
    supervisor = Supervisor()
    session = "jfactor1031-d"
    value = job(session)
    supervisor.spawn(session, value, argv(session), "launch", 60, analysis_index=0)
    assert supervisor.spawned[-1][2][-2:] == ["--gpu", "T4"]
    assert supervisor.events[-1][1]["scientific_config_modified"] is False
    assert "emulated" in supervisor.events[-1][1]["hardware_stratum"]
    collect = ["python", "launcher.py", "--collect-only", "fixture"]
    supervisor.spawn(session, value, collect, "collect", 20)
    assert supervisor.spawned[-1][2] == collect
    assert len(supervisor.events) == 1


def test_foreign_job_in_ready_queue_fails_closed():
    supervisor = Supervisor()
    supervisor.queue = [{"id": "foreign", "model_id": "foreign-model"}]
    with pytest.raises(ValueError):
        supervisor.ready_jobs()


def set_health_sequence(monkeypatch, values):
    from experiments.runners import artifact_transport

    iterator = iter(values)
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda *a, **kw:
                        {"health_code": next(iterator)})


def test_preallocation_success_before_any_model_attempt_or_source_pack(monkeypatch):
    session = "jfactor1031-d"
    supervisor = Supervisor()
    supervisor.queue = [job(session)]
    supervisor.state["owned_sessions"] = []
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing",
                                      "remote_idle"])
    ready = supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session)
    assert ready[0] == job(session)
    assert supervisor.commands == [(["colab", "new", "-s", session, "--gpu", "T4"], 55)]
    assert session in supervisor.state["owned_sessions"]
    assert supervisor.state["jobs"][job(session)["id"]]["attempts"] == 0
    assert supervisor.state["transport_preallocations"][session]["status"] == "verified_idle"
    assert supervisor.spawned == []


def test_explicit_quota_denial_does_not_package_or_consume_experiment_attempt(monkeypatch):
    session = "jfactor1031-a"
    supervisor = Supervisor()
    value = job(session)
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing"])
    calls = []

    def command(args, timeout):
        calls.append(args)
        return SimpleNamespace(returncode=1, stdout="", stderr=(
            "Backend rejected accelerator 'G4'. You may not have quota or entitlement "
            "https://private.fixture/?token=must-not-be-logged"
        ))

    supervisor.command = command
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session) is False
    assert len(calls) == 1
    assert supervisor.state["jobs"][value["id"]]["attempts"] == 0
    assert supervisor.state["jobs"][value["id"]]["status"] == "pending"
    assert supervisor.state["jobs"][value["id"]]["preallocation_failures"] == 1
    assert supervisor.backoffs[-1][1] == "preallocation_accelerator_denied_or_unavailable"
    assert supervisor.spawned == []
    assert "must-not-be-logged" not in json.dumps(supervisor.state)
    assert "must-not-be-logged" not in json.dumps(supervisor.events)


def test_quota_blocked_g4_slots_still_allow_ready_t4(monkeypatch):
    from experiments.runners import artifact_transport

    supervisor = Supervisor()
    monkeypatch.setattr(artifact_transport, "probe_existing_kernel", lambda session, **kw:
                        {"health_code": "remote_idle" if session.endswith("-d")
                         else "local_session_missing"})
    supervisor.command = lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="", stderr="Backend rejected accelerator 'G4'.")
    dispatch(supervisor)
    assert supervisor.launched == [("jfactor1031-d", job("jfactor1031-d"))]
    assert all(supervisor.state["jobs"][job(name)["id"]]["attempts"] == 0
               for name in slots.SLOT_MODELS)


def test_timeout_is_ambiguous_and_never_automatically_reallocates(monkeypatch):
    session = "jfactor1031-a"
    supervisor = Supervisor()
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing",
                                      "local_session_missing"])
    calls = []

    def command(args, timeout):
        calls.append(args)
        raise subprocess.TimeoutExpired(args, timeout)

    supervisor.command = command
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session) is False
    assert supervisor.session_dispatchable(session) is False
    assert len(calls) == 1
    assert supervisor.state["transport_preallocations"][session]["status"] == (
        "allocation_ambiguous_requires_review")
    assert supervisor.state["jobs"][job(session)["id"]]["attempts"] == 0


def test_crash_after_allocation_request_journal_prevents_duplicate_request(monkeypatch):
    session = "jfactor1031-a"
    supervisor = Supervisor()
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing",
                                      "local_session_missing"])
    calls = []

    def command(args, timeout):
        calls.append(args)
        assert supervisor.state["transport_preallocations"][session]["status"] == (
            "request_inflight_requires_review")
        raise KeyboardInterrupt()

    supervisor.command = command
    supervisor.ready_jobs()
    with pytest.raises(KeyboardInterrupt):
        supervisor.session_dispatchable(session)
    assert supervisor.session_dispatchable(session) is False
    assert len(calls) == 1


def test_existing_idle_same_hardware_reused_without_allocate():
    supervisor = Supervisor()
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d")
    assert supervisor.commands == []


def test_existing_wrong_hardware_is_preserved_never_stopped_or_reallocated(monkeypatch):
    supervisor = Supervisor()
    session = "jfactor1031-d"
    monkeypatch.setattr(slots, "cached_session_metadata", lambda *a, **k:
                        {"session": session, "cached": True, "gpu": "G4", "local_running": False})
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session) is False
    assert supervisor.commands == []
    assert supervisor.state["jobs"][job(session)["id"]]["status"] == "pending"


@pytest.mark.parametrize("code", ["remote_busy", "remote_auth_rejected", "probe_unavailable"])
def test_busy_or_unknown_never_allocates_or_stops(monkeypatch, code):
    supervisor = Supervisor()
    set_health_sequence(monkeypatch, [code])
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d") is False
    assert supervisor.commands == []


def test_existing_foreign_idle_kernel_never_adopted_or_stopped():
    supervisor = Supervisor()
    supervisor.state["owned_sessions"] = []
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d") is False
    assert supervisor.commands == []


def test_failed_ownership_save_never_sends_allocation(monkeypatch):
    supervisor = Supervisor()
    supervisor.save_result = False
    set_health_sequence(monkeypatch, ["local_session_missing"])
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d") is False
    assert supervisor.commands == []


def test_failed_inflight_journal_save_does_not_claim_request_was_sent(monkeypatch):
    supervisor = Supervisor()
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing"])
    saves = iter([None, False])
    supervisor.save = lambda: next(saves)
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d") is False
    assert supervisor.commands == []
    item = supervisor.state["transport_preallocations"]["jfactor1031-d"]
    assert item.get("status") != "request_inflight_requires_review"


def test_cache_appearing_between_checks_prevents_allocate(monkeypatch):
    supervisor = Supervisor()
    set_health_sequence(monkeypatch, ["local_session_missing", "remote_busy"])
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable("jfactor1031-d") is False
    assert supervisor.commands == []


def test_success_response_with_unverified_kernel_waits_without_model_attempt(monkeypatch):
    supervisor = Supervisor()
    session = "jfactor1031-d"
    set_health_sequence(monkeypatch, ["local_session_missing", "local_session_missing",
                                      "remote_starting"])
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session) is False
    assert len(supervisor.commands) == 1
    assert supervisor.state["jobs"][job(session)["id"]]["attempts"] == 0
    assert supervisor.state["transport_preallocations"][session]["status"] == (
        "allocation_succeeded_awaiting_kernel")


def test_prior_unknown_allocation_is_resolved_by_verified_owned_idle_kernel():
    supervisor = Supervisor()
    session = "jfactor1031-d"
    supervisor.state["transport_preallocations"] = {
        session: {"status": "allocation_ambiguous_requires_review"}
    }
    supervisor.ready_jobs()
    assert supervisor.session_dispatchable(session)
    assert supervisor.commands == []
    assert supervisor.state["transport_preallocations"][session]["status"] == "verified_idle"


@pytest.mark.parametrize("message,expected", [
    ("TooManyAssignmentsError", "allocation_capacity_wait"),
    ("RefreshError invalid_grant SECRET", "authentication_wait"),
    ("HTTPError: 401 https://secret/", "authentication_wait"),
    ("Service Unavailable https://secret/", "allocation_ambiguous_requires_review"),
])
def test_allocator_error_classification_never_returns_server_text(message, expected):
    reply = SimpleNamespace(returncode=1, stdout="", stderr=message)
    assert slots.allocation_wait_kind(reply, "G4") == expected

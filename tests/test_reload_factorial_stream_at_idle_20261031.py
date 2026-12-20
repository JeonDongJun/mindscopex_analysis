"""All process signals, audits and network reads are fabricated."""

import hashlib
import json
import signal
import zipfile
from datetime import UTC, datetime, timedelta

import pytest

from scripts import reload_factorial_stream_at_idle_20261031 as reload


@pytest.fixture(autouse=True)
def posix_signals_for_fakes(monkeypatch):
    for key, number in (("SIGSTOP", 19), ("SIGCONT", 18), ("SIGKILL", 9)):
        if not hasattr(signal, key):
            monkeypatch.setattr(signal, key, number, raising=False)


class Processes:
    def __init__(self, paths):
        self.commands = {
            100: [reload.CLI_PYTHON, str(paths.controller), "--watch"],
            101: [reload.CLI_PYTHON, str(paths.controller), "--launch"],
            102: [reload.CLI_PYTHON, str(paths.controller), "--credential-watch"],
            200: [reload.CLI_PYTHON, str(paths.controller), "--deadline-report"],
            201: [reload.CLI_PYTHON, str(paths.controller), "--report-watch"],
        }
        self.identities = {
            100: {"ppid": 1, "start_ticks": 1000},
            101: {"ppid": 100, "start_ticks": 1100},
            102: {"ppid": 101, "start_ticks": 1200},
            200: {"ppid": 1, "start_ticks": 1300},
            201: {"ppid": 1, "start_ticks": 1400},
        }
        self.child_map = {100: [101], 101: [102]}
        self.stopped = set()
        self.signals = []
        self.on_signal = None

    def argv(self, pid):
        if pid not in self.commands:
            raise FileNotFoundError()
        return list(self.commands[pid])

    def identity(self, pid):
        return dict(self.identities[pid])

    def children(self, pid):
        return list(self.child_map.get(pid, []))

    def is_stopped(self, pid):
        return pid in self.stopped

    def send(self, pid, action):
        self.signals.append((pid, action))
        if action == signal.SIGSTOP:
            self.stopped.add(pid)
        elif action == signal.SIGCONT:
            self.stopped.discard(pid)
        elif action in {signal.SIGKILL, signal.SIGTERM}:
            self.commands.pop(pid, None)
            self.stopped.discard(pid)
            for children in self.child_map.values():
                if pid in children:
                    children.remove(pid)
        if self.on_signal:
            self.on_signal(pid, action)


@pytest.fixture
def workspace(tmp_path):
    paths = reload.Paths(root=tmp_path, native=tmp_path / "native", output=tmp_path / "output")
    paths.controller.parent.mkdir(parents=True)
    paths.controller.write_text("# pinned new controller\n")
    paths.stream.write_text("# pinned new stream\n")
    now = datetime(2026, 10, 31, 12, tzinfo=UTC)
    deadline = now + timedelta(hours=16)
    jobs, rows = [], {}
    for index in (0, 1):
        for model, session in zip(reload.MODELS, reload.SESSIONS, strict=True):
            job_id = f"research_20261031_factorial_c{index:02d}_mechanism_discovery_{model}"
            jobs.append({"id": job_id})
            if model == "2b":
                run = paths.root / "results/runs" / job_id
                run.mkdir(parents=True)
                for name in ("artifacts.zip", "source.zip", "config.toml",
                             "collection_receipt.json"):
                    (run / name).write_text("CPU-fixture-only")
                rows[job_id] = {"status": "succeeded", "run_dir": str(run), "session": session}
            elif index == 0:
                rows[job_id] = {"status": "retry_wait", "failure_kind": "allocation_capacity",
                                "retry_at": (now + timedelta(minutes=10)).isoformat()}
            else:
                rows[job_id] = {"status": "pending"}
    state = {
        "jobs": rows, "owned_sessions": list(reload.SESSIONS), "active_sessions": {},
        "protected_sessions": {}, "cpu_analysis_active_job_ids": [],
        "cpu_analysis_waiting_job_ids": [], "supervisor_status": "running",
        "session_retry_at": {session: (now + timedelta(minutes=10)).isoformat()
                             for session in reload.SESSIONS[:3]},
    }
    for path in (paths.native / "state.json", paths.output / "state.json"):
        reload.atomic_json(path, state)
    reload.atomic_json(paths.queue, {
        "jobs": jobs, "cycles": [{"index": 0}, {"index": 1}], "sessions": reload.SESSIONS,
        "session_prefix": "jfactor1031", "adopt_sessions": [], "deadline": deadline.isoformat(),
        "protocol": {"model_local_streaming": True},
    })
    reload.atomic_json(paths.lease, {"deadline": deadline.isoformat()})
    reload.atomic_json(paths.native / "launch_pid.json", {
        "sessions": reload.SESSIONS, "deadline": deadline.isoformat(),
        "pids": {"controller_watchdog": 100, "deadline_report": 200, "cycle_report_watch": 201},
    })
    return paths, Processes(paths), [now], {}


def step(workspace, **kwargs):
    paths, processes, clock, tracker = workspace
    return reload.rollout_step(
        kwargs.pop("controller_sha", reload.source_sha(paths.controller)),
        kwargs.pop("stream_sha", reload.source_sha(paths.stream)),
        paths=paths, processes=processes, tracker=tracker, now=lambda: clock[0],
        auditor=kwargs.pop("auditor", lambda run: {
            "verified": True, "FULL_verified": True, "native_proof_verified": True,
            "model_id": "Qwen/Qwen3.5-2B"}),
        probe=kwargs.pop("probe", lambda name, **kw: {"health_code": "remote_idle"}),
        sleep=lambda *_args: None, **kwargs,
    )


def three(workspace, **kwargs):
    first = step(workspace, **kwargs)
    workspace[2][0] += timedelta(seconds=6)
    second = step(workspace, **kwargs)
    workspace[2][0] += timedelta(seconds=6)
    third = step(workspace, **kwargs)
    return first, second, third


def edit_state(workspace, function):
    paths = workspace[0]
    for path in (paths.native / "state.json", paths.output / "state.json"):
        value = reload.read(path)
        function(value)
        reload.atomic_json(path, value)


def test_three_quiet_observations_only_signal_local_controller_and_credential(workspace):
    results = three(workspace)
    assert [result.get("quiet_observations") for result in results[:2]] == [1, 2]
    assert results[2]["status"] == "local_idle_controller_handed_to_existing_watchdog"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGKILL),
                                    (102, signal.SIGTERM)]
    proof = reload.read(workspace[0].proof)
    assert proof["watchdog_restart_budget_consumed"] == 1
    assert proof["remote_kernels_stopped"] is False
    assert proof["lease_renewed"] is False
    assert len(proof["initial_2B_evidence"]) == 2
    assert 100 in workspace[1].commands
    assert 200 in workspace[1].commands
    assert 201 in workspace[1].commands


@pytest.mark.parametrize("field", ["active_sessions", "protected_sessions",
                                   "cpu_analysis_active_job_ids", "cpu_analysis_waiting_job_ids"])
def test_active_gpu_collector_or_cpu_work_never_paused(workspace, field):
    edit_state(workspace, lambda state: state.update({field: {"jfactor1031-d": "live"}}))
    result = three(workspace)[-1]
    assert result["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_running_initial_2B_job_never_paused(workspace):
    def change(state):
        name = next(name for name in state["jobs"] if "c01" in name and name.endswith("2b"))
        state["jobs"][name].update(status="running")

    edit_state(workspace, change)
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_initial_2B_succeeded_without_FULL_audit_is_not_enough(workspace):
    result = three(workspace, auditor=lambda run: {"verified": True, "FULL_verified": False})[-1]
    assert result["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_audits_are_cached_only_while_original_file_stat_unchanged(workspace):
    calls = []

    def auditor(run):
        calls.append(run)
        return {"verified": True, "FULL_verified": True, "native_proof_verified": True,
                "model_id": "Qwen/Qwen3.5-2B"}

    three(workspace, auditor=auditor)
    assert len(calls) == 2


@pytest.mark.parametrize("code", ["remote_busy", "remote_auth_rejected", "probe_unavailable"])
def test_busy_or_unverified_kernel_never_paused(workspace, code):
    result = three(workspace, probe=lambda name, **kw: {"health_code": code})[-1]
    assert result["status"] == "waiting_for_verified_idle_or_missing_owned_kernels"
    assert workspace[1].signals == []


def test_missing_unallocated_G4_names_and_idle_T4_are_accepted(workspace):
    result = three(workspace, probe=lambda name, **kw: {
        "health_code": "remote_idle" if name.endswith("d") else "local_session_missing"})[-1]
    assert result["status"] == "local_idle_controller_handed_to_existing_watchdog"


def test_premium_model_not_in_allocator_cooldown_defers(workspace):
    def change(state):
        name = next(name for name in state["jobs"] if "c00" in name and name.endswith("27b"))
        state["jobs"][name].update(status="succeeded")

    edit_state(workspace, change)
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_under_90_seconds_allocator_guard_never_paused(workspace):
    edit_state(workspace, lambda state: state["session_retry_at"].update({
        "jfactor1031-a": (workspace[2][0] + timedelta(seconds=80)).isoformat()}))
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_stream_flag_required(workspace):
    plan = reload.read(workspace[0].queue)
    plan["protocol"]["model_local_streaming"] = False
    reload.atomic_json(workspace[0].queue, plan)
    assert step(workspace)["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_c02_or_later_append_requires_manual_reassessment(workspace):
    plan = reload.read(workspace[0].queue)
    plan["cycles"].append({"index": 2})
    reload.atomic_json(workspace[0].queue, plan)
    assert step(workspace)["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_live_unknown_child_launcher_refuses_pause(workspace):
    process = workspace[1]
    process.commands[103] = ["python", "launch_colab.py", "live.toml"]
    process.identities[103] = {"ppid": 101, "start_ticks": 5000}
    process.child_map[101].append(103)
    assert step(workspace)["status"] == "deferred_unverified_state_preserved"
    assert process.signals == []


def test_pid_identity_reuse_never_signals_foreign_watchdog(workspace):
    workspace[1].commands[100] = ["python", "foreign.py"]
    assert step(workspace)["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_user_stop_marker_always_prevents_handoff(workspace):
    reload.atomic_json(workspace[0].native / "stop_requested.json", {"user": True})
    assert step(workspace)["status"] == "user_stop_no_reload"
    assert workspace[1].signals == []


def test_less_than_30_minutes_left_never_handoffs(workspace):
    lease = reload.read(workspace[0].lease)
    workspace[2][0] = reload.parse_deadline(lease["deadline"]) - timedelta(minutes=29)
    assert step(workspace)["status"] == "lease_less_than_30_minutes_no_reload"
    assert workspace[1].signals == []


def test_source_pin_change_prevents_handoff(workspace):
    assert step(workspace, controller_sha="a" * 64)["status"] == "pinned_source_changed_no_reload"
    assert workspace[1].signals == []


def test_dispatched_work_appearing_after_pause_is_resumed_not_killed(workspace):
    def changed(pid, action):
        if action == signal.SIGSTOP:
            edit_state(workspace, lambda state: state.update(
                active_sessions={"jfactor1031-d": "live"}))

    workspace[1].on_signal = changed
    result = three(workspace)[-1]
    assert result["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_remote_busy_after_pause_is_resumed_not_killed(workspace):
    def probe(name, **kwargs):
        return {"health_code": "remote_busy" if 101 in workspace[1].stopped else "remote_idle"}

    result = three(workspace, probe=probe)[-1]
    assert result["status"] == "deferred_remote_became_busy_or_unverified_after_pause"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_failed_proof_write_resumes_controller_without_kill(workspace):
    def write(*args):
        raise OSError("fixture")

    result = three(workspace, write=write)[-1]
    assert result["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_stop_marker_during_proof_write_prevents_kill(workspace):
    def write(path, value):
        reload.atomic_json(path, value)
        reload.atomic_json(workspace[0].native / "stop_requested.json", {"user": True})

    result = three(workspace, write=write)[-1]
    assert result["status"] == "user_stop_no_reload"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGCONT)]


def test_reused_credential_pid_is_not_terminated(workspace):
    def changed(pid, action):
        if action == signal.SIGKILL:
            workspace[1].identities[102]["start_ticks"] = 99999

    workspace[1].on_signal = changed
    assert three(workspace)[-1]["status"] == "local_idle_controller_handed_to_existing_watchdog"
    assert workspace[1].signals == [(101, signal.SIGSTOP), (101, signal.SIGKILL)]


def test_new_controller_requires_stream_activation_state_not_just_new_PID(workspace):
    three(workspace)
    processes = workspace[1]
    processes.commands[104] = [reload.CLI_PYTHON, str(workspace[0].controller), "--launch"]
    processes.identities[104] = {"ppid": 100, "start_ticks": 9000}
    processes.child_map[100] = [104]
    assert step(workspace)["status"] == "waiting_for_existing_watchdog_replacement_no_more_signals"
    edit_state(workspace, lambda state: state.update(model_local_stream={
        "schema_version": 1, "training_rule": "inverse_relation_composition", "reviews": {}}))
    result = step(workspace)
    assert result["status"] == "watchdog_reloaded_streaming_controller_verified"
    assert result["replacement_controller_pid"] == 104
    assert result["lease_renewed"] is False
    assert all(pid not in {100, 200, 201} for pid, action in processes.signals)


def known_failure_fixture(workspace, monkeypatch):
    paths = workspace[0]
    state = reload.read(paths.native / "state.json")
    run = paths.root / "results/runs" / reload.KNOWN_C01_JOB
    artifacts = run / "artifacts"
    artifacts.mkdir()
    log = ("Traceback\nFileNotFoundError: [Errno 2] No such file or directory: "
           f"'/content/mindscopex_analysis/{reload.MISSING_ASSET}'\n").encode()
    (artifacts / "job.log").write_bytes(log)
    progress = json.dumps({
        "source_run_name": reload.KNOWN_C01_JOB, "model_id": "Qwen/Qwen3.5-2B",
        "status": "failed", "complete": False, "logical_baseline_rows": 324,
        "actual_generation_calls": 471,
        "failure": f"FileNotFoundError: /content/mindscopex_analysis/{reload.MISSING_ASSET}",
    }).encode()
    (artifacts / "progress.json").write_bytes(progress)
    manifest = {
        "run_name": reload.KNOWN_C01_JOB, "job_returncode": 1,
        "files": [{"name": "job.log", "size": len(log),
                   "sha256": hashlib.sha256(log).hexdigest()},
                  {"name": "progress.json", "size": len(progress),
                   "sha256": hashlib.sha256(progress).hexdigest()}],
    }
    manifest_raw = json.dumps(manifest).encode()
    (artifacts / "artifact_manifest.json").write_bytes(manifest_raw)
    with zipfile.ZipFile(run / "artifacts.zip", "w") as archive:
        archive.writestr("job.log", log)
        archive.writestr("artifact_manifest.json", manifest_raw)
        archive.writestr("progress.json", progress)
    with zipfile.ZipFile(run / "source.zip", "w") as archive:
        archive.writestr("fixture.py", "# synthetic source missing only named manifest")
    (run / "config.toml").write_text(
        f'[run]\nname="{reload.KNOWN_C01_JOB}"\n'
        'job="lure_mechanism_factorial_v3_20261031"\n'
        '[model]\nid="Qwen/Qwen3.5-2B"\n'
    )
    pins = {name: reload.source_sha(run / name) for name in reload.KNOWN_C01_FILES}
    monkeypatch.setattr(reload, "KNOWN_C01_FILES", pins)
    reload.atomic_json(run / "collection_receipt.json", {
        "scope": "full", "archive_sha256": pins["artifacts.zip"],
        "archive_bytes": (run / "artifacts.zip").stat().st_size,
        "remote_file_manifest_available": True, "not_collected_from_full_manifest": [],
    })
    reload.atomic_json(run / "collection_status.json", {
        "status": "collected", "compute_status": "failed_or_incomplete", "scope": "full",
        "sha256": pins["artifacts.zip"], "crc_verified": True, "remote_sha256_verified": True,
    })
    reload.atomic_json(run / "exec_status.json", {
        "archive_sha256": pins["artifacts.zip"], "done_marker_seen": False, "failure_codes": [1],
    })
    assert state["jobs"][reload.KNOWN_C01_JOB]["status"] == "succeeded"
    edit_state(workspace, lambda value: value["jobs"][reload.KNOWN_C01_JOB].update(status="failed"))
    return run


def test_exact_known_c01_packaging_failure_allows_idle_handoff_not_success(workspace, monkeypatch):
    known_failure_fixture(workspace, monkeypatch)
    result = three(workspace)[-1]
    assert result["status"] == "local_idle_controller_handed_to_existing_watchdog"
    proof = reload.read(workspace[0].proof)
    evidence = proof["initial_2B_evidence"]
    assert evidence[0]["FULL_verified"] is True
    assert evidence[1]["FULL_verified"] is False
    assert evidence[1]["FULL_transport_verified"] is True
    assert evidence[1]["scientific_success"] is False
    assert evidence[1]["old_GPU_observation_will_not_be_reexecuted"] is True
    state = reload.read(workspace[0].native / "state.json")
    assert state["jobs"][reload.KNOWN_C01_JOB]["status"] == "failed"


def test_an_arbitrary_initial_failure_never_gets_same_exception(workspace):
    edit_state(workspace, lambda value: value["jobs"][reload.KNOWN_C01_JOB].update(status="failed"))
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


@pytest.mark.parametrize("file,key,value", [
    ("exec_status.json", "done_marker_seen", True),
    ("exec_status.json", "failure_codes", [2]),
    ("collection_status.json", "remote_sha256_verified", False),
    ("collection_status.json", "crc_verified", False),
    ("collection_status.json", "compute_status", "validated_complete"),
    ("collection_receipt.json", "scope", "critical"),
])
def test_known_failure_still_requires_exact_failed_compute_FULL_transport(
    workspace, monkeypatch, file, key, value
):
    run = known_failure_fixture(workspace, monkeypatch)
    payload = reload.read(run / file)
    payload[key] = value
    reload.atomic_json(run / file, payload)
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_known_failure_archive_bytes_cannot_be_replaced(workspace, monkeypatch):
    run = known_failure_fixture(workspace, monkeypatch)
    (run / "artifacts.zip").write_bytes(b"different archive")
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_manifest_present_failure_is_not_the_same_source_omission(workspace, monkeypatch):
    run = known_failure_fixture(workspace, monkeypatch)
    with zipfile.ZipFile(run / "source.zip", "a") as archive:
        archive.writestr(reload.MISSING_ASSET, "{}")
    monkeypatch.setitem(reload.KNOWN_C01_FILES, "source.zip", reload.source_sha(run / "source.zip"))
    assert three(workspace)[-1]["status"] == "deferred_unverified_state_preserved"
    assert workspace[1].signals == []


def test_exact_failed_protection_may_remain_until_replacement_controller_releases_it(
    workspace, monkeypatch
):
    known_failure_fixture(workspace, monkeypatch)
    edit_state(workspace, lambda state: state.update(
        protected_sessions={"jfactor1031-d": reload.KNOWN_C01_JOB}))
    assert three(workspace)[-1]["status"] == "local_idle_controller_handed_to_existing_watchdog"
    state = reload.read(workspace[0].native / "state.json")
    assert state["protected_sessions"] == {"jfactor1031-d": reload.KNOWN_C01_JOB}
    assert state["jobs"][reload.KNOWN_C01_JOB]["status"] == "failed"

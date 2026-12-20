from __future__ import annotations

import subprocess

from experiments.runners import launch_colab as launch


def test_exact_local_lookup_has_no_sync_tokens_or_foreign_session_reads(monkeypatch):
    monkeypatch.setattr(launch, "_kernel_health_command", lambda name, timeout: [
        "cli-python", "-c", "old probe"])
    command = launch.local_session_status_command("greedy1006-a")
    assert command[:2] == ["cli-python", "-c"]
    source = command[2]
    assert "StateStore().get('greedy1006-a')" in source
    assert "sync" not in source and "prune" not in source
    assert "state.url" not in source and "state.token" not in source
    assert "Hardware:" in source and "Local Status:" in source
    assert "hardware = 'CPU'" in source


def test_known_gpu_reuse_never_calls_cli_status_or_stop(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "local_session_status_command", lambda name: [
        "cli-python", "-c", "exact read-only lookup"])

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "Hardware: G4 | Local Status: IDLE\n")

    monkeypatch.setattr(launch.subprocess, "run", run)
    monkeypatch.setattr(launch, "run_cmd", lambda *args: (_ for _ in ()).throw(
        AssertionError("must not stop an existing matching session")))
    launch.ensure_session("greedy1006-a", "G4", None,
                          allocation_attempts=1, allocation_retry_delay=0)
    assert len(calls) == 1
    assert calls[0][0][0] == "cli-python"
    assert calls[0][1]["timeout"] == 15


def test_missing_record_allocates_exact_requested_name_without_global_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "local_session_status_command", lambda name: [
        "cli-python", "-c", "exact lookup"])

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1 if len(calls) == 1 else 0,
                                           "Session not found\n" if len(calls) == 1 else "")

    monkeypatch.setattr(launch.subprocess, "run", run)
    launch.ensure_session("greedy1006-c", "G4", None,
                          allocation_attempts=1, allocation_retry_delay=0)
    assert calls[1] == ["colab", "new", "-s", "greedy1006-c", "--gpu", "G4"]
    assert not any(command[:2] in (["colab", "status"], ["colab", "stop"])
                   for command in calls)

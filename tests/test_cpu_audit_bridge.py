from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import cpu_audit_bridge as bridge

SCRIPT = bridge.WSL_ROOT + "/scripts/append_greedy_width_transfer_20261006.py"
RUN = bridge.WSL_ROOT + "/results/runs/20261006-frozen-source"


def test_exact_repo_path_conversion_and_no_shell_command():
    command = bridge.bridge_command(SCRIPT, ["--audit-run", RUN])
    assert command == [
        bridge.WINDOWS_PYTHON,
        "D:\\dev\\colab\\scripts\\append_greedy_width_transfer_20261006.py",
        "--audit-run",
        "D:\\dev\\colab\\results\\runs\\20261006-frozen-source",
    ]
    assert bridge.bridge_command(SCRIPT, ["--analyze-run", "results/runs/source"])[2:] == [
        "--analyze-run",
        "D:\\dev\\colab\\results\\runs\\source",
    ]


@pytest.mark.parametrize(
    "script,args",
    [
        (SCRIPT, ["--apply"]),
        (SCRIPT, ["--audit-run", RUN, "--apply"]),
        (SCRIPT, ["--queue", "experiments/queues/live.json"]),
        (SCRIPT, ["--audit-run", RUN, "--analyze-run", RUN]),
        ("scripts/other.py", ["--audit-run", RUN]),
        ("/other/scripts/append_greedy_width_transfer_20261006.py", ["--audit-run", RUN]),
        (SCRIPT, ["--audit-run", "/tmp/outside"]),
        (SCRIPT, ["--audit-run", "results/runs/../private"]),
        (SCRIPT, ["--audit-run", "results/runs/source/nested"]),
        (SCRIPT, ["--audit-run", "D:\\dev\\colab\\results\\runs\\source"]),
        (SCRIPT, ["--audit-run", "results/runs/source\nsecret"]),
        (SCRIPT, ["--audit-run", "results/runs/C:"]),
        (SCRIPT, ["--audit-run", "results/runs/source;command"]),
    ],
)
def test_build_apply_arbitrary_scripts_and_outside_paths_are_refused(script, args):
    with pytest.raises(bridge.AuditBridgeRefused):
        bridge.bridge_command(script, args)


def test_other_workspace_cannot_be_routed():
    with pytest.raises(bridge.AuditBridgeRefused):
        bridge.bridge_command(SCRIPT, ["--audit-run", RUN], root="/mnt/d/dev/other")


@pytest.mark.parametrize("name", sorted(bridge.NATIVE_CPU_SCRIPTS))
def test_fixed_supported_auditors_can_use_linux_cpu_without_condition_changes(name):
    script = bridge.WSL_ROOT + "/scripts/" + name
    assert bridge.bridge_command(script, ["--audit-run", RUN], native=True) == [
        bridge.NATIVE_CPU_PYTHON, script, "--audit-run", RUN]
    with pytest.raises(bridge.AuditBridgeRefused):
        bridge.bridge_command(script, ["--audit-run", RUN, "--apply"], native=True)


def test_native_route_cannot_accept_arbitrary_interpreter_or_unapproved_script():
    with pytest.raises(bridge.AuditBridgeRefused):
        bridge.bridge_command(SCRIPT, ["--audit-run", RUN], native=True)
    with pytest.raises(bridge.AuditBridgeRefused):
        bridge.bridge_command(SCRIPT, ["--audit-run", RUN], native="/tmp/python")


@pytest.mark.parametrize(
    "platform,available,args",
    [
        ("win32", False, ["--audit-run", RUN]),
        ("linux", True, ["--audit-run", RUN]),
        ("linux", False, ["--apply"]),
        ("linux", False, []),
    ],
)
def test_normal_local_and_non_audit_commands_are_never_bridged(platform, available, args):
    assert (
        bridge.maybe_bridge_audit(
            SCRIPT,
            args,
            platform=platform,
            torch_available=available,
            runner=lambda *a, **k: pytest.fail("subprocess"),
        )
        is None
    )


def mock_existing_paths(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    monkeypatch.setattr(Path, "is_dir", lambda _: True)
    monkeypatch.setattr(Path, "resolve", lambda self, *args, **kwargs: self)


def test_bounded_cpu_child_preserves_flags_stdout_stderr_and_exit(monkeypatch, capsys):
    mock_existing_paths(monkeypatch)
    calls = []

    def child(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 7, b"exact stdout\n", b"exact stderr\n")

    assert (
        bridge.maybe_bridge_audit(
            SCRIPT, ["--analyze-run", RUN], platform="linux", torch_available=False, runner=child
        )
        == 7
    )
    output = capsys.readouterr()
    assert output.out == "exact stdout\n"
    assert output.err == "exact stderr\n"
    command, options = calls[0]
    assert command[2] == "--analyze-run"
    assert options["shell"] is False
    assert options["timeout"] == 90
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert options["env"]["PYTHONIOENCODING"] == "utf-8"


def test_missing_venv_never_installs_or_executes(monkeypatch, capsys):
    monkeypatch.setattr(Path, "is_file", lambda _: False)
    assert (
        bridge.maybe_bridge_audit(
            SCRIPT,
            ["--audit-run", RUN],
            platform="linux",
            torch_available=False,
            runner=lambda *a, **k: pytest.fail("subprocess"),
        )
        == 78
    )
    assert "unavailable" in capsys.readouterr().err


def test_timeout_is_bounded_and_does_not_retry(monkeypatch, capsys):
    mock_existing_paths(monkeypatch)
    calls = []

    def child(command, **kwargs):
        calls.append(command)
        raise subprocess.TimeoutExpired(command, 90, output=b"partial\n", stderr=b"partial error\n")

    assert (
        bridge.maybe_bridge_audit(
            SCRIPT, ["--audit-run", RUN], platform="linux", torch_available=False, runner=child
        )
        == 124
    )
    assert len(calls) == 1
    output = capsys.readouterr()
    assert output.out == "partial\n"
    assert "partial error" in output.err
    assert "timed out" in output.err


def test_mixed_apply_audit_never_reaches_subprocess(monkeypatch):
    mock_existing_paths(monkeypatch)
    assert (
        bridge.maybe_bridge_audit(
            SCRIPT,
            ["--audit-run", RUN, "--apply"],
            platform="linux",
            torch_available=False,
            runner=lambda *a, **k: pytest.fail("subprocess"),
        )
        == 78
    )

"""Mock all Windows power calls: tests never change this PC's power state."""

from __future__ import annotations

import ctypes
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest import mock

import pytest

from scripts import research_keepawake as keepawake


class FakeClock:
    def __init__(self):
        self.started = datetime(2026, 10, 5, 22, tzinfo=keepawake.KST)
        self.seconds = 0.0
        self.wall_offset = 0.0
        self.sleeps = []

    def now(self):
        return self.started + timedelta(seconds=self.seconds + self.wall_offset)

    def monotonic(self):
        return self.seconds

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.seconds += seconds


def run_mocked(tmp_path, clock, state, *, seconds=95, **kwargs):
    return keepawake.run_keepawake(
        clock.started + timedelta(seconds=seconds),
        heartbeat_json=tmp_path / "heartbeat.json", platform="win32",
        execution_state=state, now=clock.now, monotonic=clock.monotonic,
        sleeper=kwargs.pop("sleeper", clock.sleep), **kwargs,
    )


def test_deadline_requires_explicit_timezone_and_normalizes_to_seoul():
    deadline = keepawake.parse_deadline("2026-10-06T14:00:00+00:00")
    assert deadline.isoformat() == "2026-10-06T23:00:00+09:00"
    assert keepawake.parse_deadline("2026-10-06T14:00:00Z") == deadline
    for invalid in ("2026-10-06T23:00:00", "tomorrow", None):
        with pytest.raises(ValueError, match="offset|timezone-aware"):
            keepawake.parse_deadline(invalid)


@pytest.mark.parametrize("hours", [-1, 0, 48.0001, 100])
def test_invalid_duration_never_calls_power_api_or_writes_heartbeat(tmp_path, hours):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    with pytest.raises(ValueError, match="future.*48 hours"):
        run_mocked(tmp_path, clock, state, seconds=hours * 3600)
    state.assert_not_called()
    assert not (tmp_path / "heartbeat.json").exists()


@pytest.mark.parametrize("interval", [0, 29.999, 60.001, float("nan")])
def test_heartbeat_interval_is_bounded(tmp_path, interval):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    with pytest.raises(ValueError, match="between 30 and 60"):
        run_mocked(tmp_path, clock, state, heartbeat_seconds=interval)
    state.assert_not_called()


def test_deadline_releases_system_request_without_display_or_away_flags(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    result = run_mocked(tmp_path, clock, state)
    assert state.call_args_list == [
        mock.call(0x80000001), mock.call(0x80000001), mock.call(0x80000001),
        mock.call(0x80000000),
    ]
    assert clock.sleeps == [45, 45, 5]
    assert result["status"] == "stopped"
    assert result["stop_reason"] == "deadline_reached"
    assert result["heartbeat_count"] == 3
    assert result["remaining_seconds"] == 0
    assert result["elapsed_seconds"] == 95
    assert not result["windows_request_active"]
    assert not result["global_power_settings_changed"]
    assert not result["display_required"]
    assert not result["manual_sleep_or_shutdown_blocked"]
    assert result["timezone"] == "Asia/Seoul"
    assert result["deadline"].endswith("+09:00")
    assert json.loads((tmp_path / "heartbeat.json").read_text()) == result


@pytest.mark.parametrize("interval", [30, 60])
def test_allowed_heartbeat_endpoints_and_max_duration_boundary(tmp_path, interval):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    # Stop after one heartbeat; validate the 48-hour boundary without waiting.
    result = run_mocked(
        tmp_path, clock, state, seconds=48 * 3600, heartbeat_seconds=interval,
        should_stop=lambda: clock.seconds > 0,
    )
    assert clock.sleeps == [interval]
    assert result["stop_reason"] == "stop_requested"
    assert state.call_args_list == [mock.call(keepawake.REQUEST_FLAGS),
                                    mock.call(keepawake.ES_CONTINUOUS)]


def test_clock_rollback_cannot_extend_monotonic_deadline(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)

    def rollback_sleep(seconds):
        clock.sleep(seconds)
        clock.wall_offset -= 3600

    result = run_mocked(tmp_path, clock, state, sleeper=rollback_sleep)
    assert clock.seconds == 95
    assert result["remaining_seconds"] == 0
    assert result["stop_reason"] == "deadline_reached"
    assert state.call_args_list[-1] == mock.call(keepawake.ES_CONTINUOUS)


def test_clock_jump_forward_releases_before_original_duration(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)

    def forward_sleep(seconds):
        clock.sleep(seconds)
        clock.wall_offset += 3600

    result = run_mocked(tmp_path, clock, state, sleeper=forward_sleep)
    assert clock.seconds == 45
    assert result["stop_reason"] == "deadline_reached"
    assert state.call_args_list[-1] == mock.call(keepawake.ES_CONTINUOUS)


def test_keyboard_interrupt_releases_request_and_records_final_status(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    with pytest.raises(KeyboardInterrupt):
        run_mocked(tmp_path, clock, state, sleeper=mock.Mock(side_effect=KeyboardInterrupt))
    assert state.call_args_list == [mock.call(keepawake.REQUEST_FLAGS),
                                    mock.call(keepawake.ES_CONTINUOUS)]
    final = json.loads((tmp_path / "heartbeat.json").read_text())
    assert final["status"] == "interrupted"
    assert not final["windows_request_active"]


def test_late_api_failure_still_releases_previous_requirement(tmp_path):
    clock = FakeClock()
    state = mock.Mock(side_effect=[keepawake.ES_CONTINUOUS, OSError("mock failure"),
                                   keepawake.REQUEST_FLAGS])
    with pytest.raises(OSError, match="mock failure"):
        run_mocked(tmp_path, clock, state)
    assert state.call_args_list[-1] == mock.call(keepawake.ES_CONTINUOUS)
    final = json.loads((tmp_path / "heartbeat.json").read_text())
    assert final["status"] == "error"
    assert not final["windows_request_active"]


def test_unaccepted_initial_request_never_claims_awake(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=0)
    with pytest.raises(OSError, match="not accepted"):
        run_mocked(tmp_path, clock, state)
    assert state.call_args_list == [mock.call(keepawake.REQUEST_FLAGS)]
    final = json.loads((tmp_path / "heartbeat.json").read_text())
    assert final["status"] == "error"
    assert not final["windows_request_active"]


def test_heartbeat_write_failure_releases_requirement_without_masking_error(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    writer = mock.Mock(side_effect=PermissionError("mock heartbeat denied"))
    with pytest.raises(PermissionError, match="heartbeat denied"):
        run_mocked(tmp_path, clock, state, writer=writer)
    assert state.call_args_list[-1] == mock.call(keepawake.ES_CONTINUOUS)
    assert writer.call_args.args[1]["status"] == "error"
    assert not writer.call_args.args[1]["windows_request_active"]


def test_release_failure_is_reported_not_silently_marked_released(tmp_path):
    clock = FakeClock()
    state = mock.Mock(side_effect=[keepawake.ES_CONTINUOUS, 0])
    with pytest.raises(RuntimeError, match="during release"):
        run_mocked(tmp_path, clock, state, seconds=10)
    final = json.loads((tmp_path / "heartbeat.json").read_text())
    assert final["status"] == "release_failed"
    assert final["windows_request_active"]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_nonwindows_fallback_is_explicit_and_never_waits_or_calls_native_api(tmp_path, platform):
    clock = FakeClock()
    state = mock.Mock()
    sleeper = mock.Mock()
    with mock.patch.object(keepawake, "windows_execution_state") as native:
        result = keepawake.run_keepawake(
            clock.started + timedelta(hours=1), platform=platform, execution_state=state,
            now=clock.now, monotonic=clock.monotonic, sleeper=sleeper,
            heartbeat_json=tmp_path / "heartbeat.json",
        )
    assert result["status"] == "unsupported_platform"
    assert not result["windows_request_active"]
    state.assert_not_called()
    sleeper.assert_not_called()
    native.assert_not_called()


def test_ctypes_binding_uses_uint32_and_checks_null_return_without_real_power_calls():
    native = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    kernel = SimpleNamespace(SetThreadExecutionState=native)
    with mock.patch.object(ctypes, "WinDLL", return_value=kernel, create=True) as dll:
        apply = keepawake.windows_execution_state()
        assert apply(keepawake.REQUEST_FLAGS) == keepawake.ES_CONTINUOUS
    dll.assert_called_once_with("kernel32", use_last_error=True)
    assert native.argtypes == [ctypes.c_uint32]
    assert native.restype is ctypes.c_uint32
    native.assert_called_once_with(keepawake.REQUEST_FLAGS)
    native.return_value = 0
    with mock.patch.object(ctypes, "get_last_error", return_value=5, create=True):
        with pytest.raises(OSError, match="SetThreadExecutionState failed"):
            apply(keepawake.REQUEST_FLAGS)


def test_atomic_json_retries_without_truncating_existing_heartbeat(tmp_path, monkeypatch):
    path = tmp_path / "heartbeat.json"
    keepawake.atomic_json(path, {"old": True})
    original = keepawake.os.replace
    calls = 0

    def transient(source, destination):
        nonlocal calls
        calls += 1
        if calls < 3:
            assert json.loads(path.read_text()) == {"old": True}
            raise PermissionError("mock sharing violation")
        return original(source, destination)

    monkeypatch.setattr(keepawake.os, "replace", transient)
    monkeypatch.setattr(keepawake.time, "sleep", lambda _: None)
    keepawake.atomic_json(path, {"new": True})
    assert calls == 3
    assert json.loads(path.read_text()) == {"new": True}
    assert len(list(tmp_path.iterdir())) == 1


def test_cli_requires_deadline_and_returns_error_for_nonwindows_fallback(tmp_path):
    with pytest.raises(SystemExit) as exc:
        keepawake.main([])
    assert exc.value.code == 2
    with (mock.patch.object(keepawake, "run_keepawake", return_value={
        "status": "unsupported_platform"}) as run,
          mock.patch.object(keepawake.signal, "signal"), mock.patch("builtins.print")):
        code = keepawake.main([
            "--deadline", "2026-10-06T23:00:00+09:00",
            "--heartbeat-json", str(tmp_path / "heartbeat.json"),
        ])
    assert code == 2
    assert run.call_args.args[0] == "2026-10-06T23:00:00+09:00"
    assert run.call_args.kwargs["heartbeat_seconds"] == 45


def test_naive_datetime_argument_never_calls_native_api(tmp_path):
    state = mock.Mock()
    with pytest.raises(ValueError, match="timezone-aware"):
        keepawake.run_keepawake(datetime(2026, 10, 6, 23), execution_state=state,
                               heartbeat_json=tmp_path / "heartbeat.json")
    state.assert_not_called()


def test_aware_utc_datetime_input_reports_kst(tmp_path):
    clock = FakeClock()
    state = mock.Mock(return_value=keepawake.ES_CONTINUOUS)
    deadline = (clock.started + timedelta(seconds=20)).astimezone(UTC)
    result = keepawake.run_keepawake(
        deadline, platform="win32", execution_state=state, now=clock.now,
        monotonic=clock.monotonic, sleeper=clock.sleep,
        heartbeat_json=tmp_path / "heartbeat.json",
    )
    assert result["deadline"] == "2026-10-05T22:00:20+09:00"

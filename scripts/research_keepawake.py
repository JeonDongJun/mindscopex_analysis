"""Keep a Windows experiment supervisor awake until an explicit short deadline.

Only the current thread requests ES_SYSTEM_REQUIRED | ES_CONTINUOUS. No power
plan, display requirement, away mode, or shutdown/suspend policy is changed.
Manual sleep and closing a laptop lid remain under the user's control.

API reference:
https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parents[1]
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
REQUEST_FLAGS = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
MAX_DURATION = timedelta(hours=48)

try:
    KST = ZoneInfo("Asia/Seoul")
except ZoneInfoNotFoundError:
    # Native Windows Python may lack tzdata. Only the next 48 hours are allowed;
    # present-day Seoul is UTC+09 and has no DST transition in this interval.
    KST = timezone(timedelta(hours=9), "Asia/Seoul")


def parse_deadline(value):
    """Require an explicit offset; normalize reporting to Asia/Seoul."""
    try:
        deadline = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "deadline must be an ISO-8601 datetime with an explicit UTC offset"
        ) from exc
    if deadline.tzinfo is None or deadline.utcoffset() is None:
        raise ValueError("deadline must be timezone-aware, e.g. 2026-10-06T23:00:00+09:00")
    return deadline.astimezone(KST)


def current_time():
    return datetime.now(KST)


def atomic_json(path, value, *, replace_attempts=8):
    """A failed sharing-violation retry must leave the earlier heartbeat valid."""
    if replace_attempts < 1:
        raise ValueError("replace_attempts must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(replace_attempts):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt + 1 == replace_attempts:
                    raise
                time.sleep(min(0.05 * (attempt + 1), 0.2))
    finally:
        temporary.unlink(missing_ok=True)


def windows_execution_state():
    """Resolve the native API only on Windows; tests inject or mock this handle."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = kernel.SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32

    def apply(flags):
        previous = function(flags)
        if previous == 0:
            raise OSError(ctypes.get_last_error(), "SetThreadExecutionState failed")
        return int(previous)

    return apply


def run_keepawake(
    deadline,
    *,
    heartbeat_json=None,
    heartbeat_seconds=45.0,
    platform=None,
    execution_state=None,
    now=current_time,
    monotonic=time.monotonic,
    sleeper=time.sleep,
    should_stop=lambda: False,
    writer=atomic_json,
):
    """Run on one native thread, releasing the request in every normal/error exit.

    Non-Windows callers get an explicit unsupported status without waiting or
    pretending to keep their Windows host awake. Clock rollback cannot extend
    the requested duration: a monotonic deadline is enforced as well.
    """
    deadline = parse_deadline(deadline) if isinstance(deadline, str) else deadline
    if not isinstance(deadline, datetime) or deadline.tzinfo is None:
        raise ValueError("deadline must be a timezone-aware datetime")
    if deadline.utcoffset() is None:
        raise ValueError("deadline must carry an explicit UTC offset")
    deadline = deadline.astimezone(KST)
    if not 30 <= heartbeat_seconds <= 60:
        raise ValueError("heartbeat_seconds must be between 30 and 60")
    started_at = now()
    duration = deadline - started_at
    if duration <= timedelta(0) or duration > MAX_DURATION:
        raise ValueError("deadline must be in the future and at most 48 hours away")
    started_monotonic = monotonic()
    monotonic_deadline = started_monotonic + duration.total_seconds()
    platform = sys.platform if platform is None else platform
    heartbeat_json = (
        ROOT / "results/runtime/research_keepawake.json"
        if heartbeat_json is None else Path(heartbeat_json)
    )
    active = False
    heartbeat_count = 0
    status = "starting"
    stop_reason = None
    error = None
    release_error = None
    thread_id = threading.get_ident()

    def payload():
        wall = now()
        tick = monotonic()
        return {
            "schema_version": 1,
            "pid": os.getpid(),
            "thread_id": thread_id,
            "platform": platform,
            "status": status,
            "started_at": started_at.astimezone(KST).isoformat(),
            "heartbeat_at": wall.astimezone(KST).isoformat(),
            "deadline": deadline.isoformat(),
            "timezone": "Asia/Seoul",
            "heartbeat_seconds": heartbeat_seconds,
            "heartbeat_count": heartbeat_count,
            "elapsed_seconds": max(0.0, tick - started_monotonic),
            "remaining_seconds": max(0.0, min(
                (deadline - wall).total_seconds(), monotonic_deadline - tick
            )),
            "windows_request_active": active,
            "request_flags": REQUEST_FLAGS,
            "scope": "current_native_thread_lifetime",
            "global_power_settings_changed": False,
            "display_required": False,
            "manual_sleep_or_shutdown_blocked": False,
            "stop_reason": stop_reason,
            "error": error,
            "release_error": release_error,
        }

    if platform != "win32":
        status = "unsupported_platform"
        stop_reason = "Native Windows Python is required; WSL/Linux cannot hold the host awake."
        result = payload()
        writer(heartbeat_json, result)
        return result

    try:
        execution_state = (
            windows_execution_state() if execution_state is None else execution_state
        )
        while True:
            if should_stop():
                status, stop_reason = "stopped", "stop_requested"
                break
            remaining = min(
                (deadline - now()).total_seconds(), monotonic_deadline - monotonic()
            )
            if remaining <= 0:
                status, stop_reason = "stopped", "deadline_reached"
                break
            previous = execution_state(REQUEST_FLAGS)
            if not previous:
                raise OSError("SetThreadExecutionState returned zero (request not accepted)")
            active = True
            heartbeat_count += 1
            status = "running"
            writer(heartbeat_json, payload())
            sleeper(min(float(heartbeat_seconds), remaining))
    except KeyboardInterrupt:
        status, stop_reason = "interrupted", "keyboard_interrupt"
        raise
    except BaseException as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        pending_exception = sys.exc_info()[0] is not None
        if active:
            try:
                if not execution_state(ES_CONTINUOUS):
                    raise OSError("SetThreadExecutionState returned zero during release")
                active = False
            except Exception as exc:
                release_error = f"{type(exc).__name__}: {exc}"
                status = "release_failed"
        final = payload()
        try:
            writer(heartbeat_json, final)
        except Exception:
            if not pending_exception and release_error is None:
                raise
        if release_error is not None and not pending_exception:
            raise RuntimeError(release_error)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True, help="ISO timestamp with timezone offset")
    parser.add_argument("--heartbeat-json", type=Path,
                        default=ROOT / "results/runtime/research_keepawake.json")
    parser.add_argument("--heartbeat-seconds", type=float, default=45.0)
    args = parser.parse_args(argv)
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    try:
        try:
            result = run_keepawake(
                args.deadline, heartbeat_json=args.heartbeat_json,
                heartbeat_seconds=args.heartbeat_seconds, should_stop=lambda: stopping,
            )
        except ValueError as exc:
            parser.error(str(exc))
        except KeyboardInterrupt:
            return 130
        print(json.dumps(result, ensure_ascii=False))
        return 2 if result["status"] == "unsupported_platform" else 0
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())

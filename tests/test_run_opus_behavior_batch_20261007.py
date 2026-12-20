from datetime import UTC, datetime, timedelta

import pytest

from scripts.run_opus_behavior_batch_20261007 import SESSIONS, commands


def test_commands_are_exact_owned_and_finite():
    now = datetime(2026, 10, 7, 0, 0, tzinfo=UTC)
    plan = {
        "deadline": (now + timedelta(hours=4)).isoformat(),
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "remote_health_probes": True,
    }
    result = commands(plan, now=now)
    assert "--watchdog" in result["controller"]
    assert "--force" not in result["credential_watch"]
    assert "--dataset" in result["report"]
    assert "--save" in result["report"]
    assert not any("status" == item for row in result.values() for item in row)
    assert "--state" in result["controller"]


@pytest.mark.parametrize("hours", [-1, 0, 7])
def test_deadline_rejected(hours):
    now = datetime(2026, 10, 7, 0, 0, tzinfo=UTC)
    plan = {
        "deadline": (now + timedelta(hours=hours)).isoformat(),
        "sessions": SESSIONS,
        "adopt_sessions": [],
    }
    with pytest.raises(ValueError):
        commands(plan, now=now)


@pytest.mark.parametrize(
    "sessions,adopt",
    [
        (["foreign-a", "foreign-b", "foreign-c"], []),
        (SESSIONS + ["opus1007-d"], []),
        (SESSIONS, ["targeted1007-a"]),
    ],
)
def test_foreign_or_fourth_session_rejected(sessions, adopt):
    now = datetime(2026, 10, 7, 0, 0, tzinfo=UTC)
    plan = {
        "deadline": (now + timedelta(hours=4)).isoformat(),
        "sessions": sessions,
        "adopt_sessions": adopt,
    }
    with pytest.raises(ValueError):
        commands(plan, now=now)


def test_naive_deadline_rejected():
    now = datetime(2026, 10, 7, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError):
        commands(
            {"deadline": "2026-10-07T04:00:00", "sessions": SESSIONS, "adopt_sessions": []}, now=now
        )

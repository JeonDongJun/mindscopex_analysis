from datetime import UTC, datetime, timedelta

import pytest

from experiments.runners.launch_colab import (
    FULL_ARCHIVE_REQUIRED_JOBS,
    JOB_PATHS,
    SUMMARY_REQUIRED_JOBS,
)
from scripts.run_opus_common_budget_20261007 import JOB_PREFIX, MODELS, SESSIONS, commands


def plan(now):
    return {
        "deadline": (now + timedelta(hours=3)).isoformat(),
        "session_prefix": "opusb1007",
        "sessions": SESSIONS,
        "adopt_sessions": [],
        "remote_health_probes": True,
        "jobs": [{"id": JOB_PREFIX + key + "_v1", "max_attempts": 1} for key in MODELS],
    }


def test_owned_finite_once_compute_commands():
    now = datetime(2026, 10, 7, 10, 0, tzinfo=UTC)
    result = commands(plan(now), now=now)
    assert "--watchdog" in result["controller"]
    assert "--report" in result["report"]
    assert "--force" not in result["credentials"]
    assert not any("status" == arg for argv in result.values() for arg in argv)
    assert SESSIONS == ["opusb1007-a", "opusb1007-b", "opusb1007-c"]


@pytest.mark.parametrize("hours", [-1, 0, 5])
def test_invalid_deadline(hours):
    now = datetime(2026, 10, 7, 10, 0, tzinfo=UTC)
    proposal = plan(now)
    proposal["deadline"] = (now + timedelta(hours=hours)).isoformat()
    with pytest.raises(ValueError):
        commands(proposal, now=now)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sessions", ["foreign-a", "foreign-b", "foreign-c"]),
        ("adopt_sessions", [SESSIONS[0]]),
        ("remote_health_probes", False),
        ("session_prefix", "opus1007"),
    ],
)
def test_wrong_namespace_or_adoption_rejected(field, value):
    now = datetime(2026, 10, 7, 10, 0, tzinfo=UTC)
    proposal = plan(now)
    proposal[field] = value
    with pytest.raises(ValueError):
        commands(proposal, now=now)


def test_repeated_compute_rejected():
    now = datetime(2026, 10, 7, 10, 0, tzinfo=UTC)
    proposal = plan(now)
    proposal["jobs"][0]["max_attempts"] = 2
    with pytest.raises(ValueError):
        commands(proposal, now=now)


def test_full_archives_and_summaries_mandatory():
    name = "targeted_opus_common_budget_20261007"
    assert JOB_PATHS[name] == "experiments/jobs/targeted_opus_common_budget_20261007.py"
    assert name in FULL_ARCHIVE_REQUIRED_JOBS
    assert name in SUMMARY_REQUIRED_JOBS

import copy

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.continue_targeted_validation_20261007 import extend_stopped


def stopped():
    job = {"id": "old", "config": "frozen.toml"}
    plan = {
        "session_prefix": "targeted1007",
        "adopt_sessions": [],
        "deadline": "2026-10-07T05:30:00+09:00",
        "jobs": [job],
    }
    state = {
        "session_prefix": plan["session_prefix"],
        "deadline": plan["deadline"],
        "supervisor_status": "queue_exhausted",
        "active_sessions": {},
        "protected_sessions": {},
        "owned_sessions": ["targeted1007-a"],
        "jobs": {"old": {"status": "succeeded", "fingerprint": fingerprint(job)}},
    }
    return plan, state


def new_job():
    return {"id": "new", "config": "new.toml", "decoding": "greedy", "max_attempts": 1}


def test_extends_only_scheduling_and_preserves_exact_evidence():
    plan, state = stopped()
    before = copy.deepcopy((plan, state))
    new_plan, new_state = extend_stopped(plan, state, [new_job()])
    assert (plan, state) == before
    assert new_state["jobs"] == state["jobs"]
    assert new_plan["jobs"][0] == plan["jobs"][0]
    assert new_state["owned_sessions"] == []
    assert new_state["deadline"] == new_plan["deadline"] == "2026-10-07T07:30:00+09:00"


@pytest.mark.parametrize(
    "field,value",
    [
        ("supervisor_status", "running"),
        ("active_sessions", {"targeted1007-a": "old"}),
        ("protected_sessions", {"targeted1007-a": "old"}),
    ],
)
def test_refuses_to_interrupt_compute_or_collection(field, value):
    plan, state = stopped()
    state[field] = value
    with pytest.raises(ValueError, match="stopped"):
        extend_stopped(plan, state, [new_job()])


def test_refuses_unfinished_job():
    plan, state = stopped()
    state["jobs"]["old"]["status"] = "collecting"
    with pytest.raises(ValueError, match="in_progress"):
        extend_stopped(plan, state, [new_job()])


def test_refuses_changed_scientific_definition():
    plan, state = stopped()
    plan["jobs"][0]["config"] = "changed.toml"
    with pytest.raises(ValueError, match="changed_job"):
        extend_stopped(plan, state, [new_job()])


def test_refuses_deadline_shortening():
    plan, state = stopped()
    with pytest.raises(ValueError, match="later"):
        extend_stopped(plan, state, [new_job()], deadline="2026-10-07T04:00:00+09:00")

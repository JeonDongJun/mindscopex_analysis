import copy

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.prepare_targeted_validation_20261007 import combine


def history():
    job = {"id": "completed", "config": "original.toml"}
    plan = {"deadline": "2026-10-06T23:00:00+09:00", "jobs": [job]}
    state = {
        "deadline": plan["deadline"],
        "jobs": {"completed": {"status": "succeeded", "fingerprint": fingerprint(job)}},
    }
    return plan, state


def test_imports_only_terminal_history_without_changing_originals():
    plan, state = history()
    before = copy.deepcopy((plan, state))
    new_plan, new_state = combine(plan, state, [{"id": "new", "config": "new.toml"}])
    assert (plan, state) == before
    assert new_plan["jobs"][0] == plan["jobs"][0]
    assert new_state["jobs"] == state["jobs"]
    assert "new" not in new_state["jobs"]
    assert new_state["owned_sessions"] == []
    assert new_plan["adopt_sessions"] == []
    assert new_plan["sessions"] == ["targeted1007-a", "targeted1007-b", "targeted1007-c"]


@pytest.mark.parametrize("status", ["pending", "running", "collecting", "analysing"])
def test_rejects_any_unfinished_history(status):
    plan, state = history()
    state["jobs"]["completed"]["status"] = status
    with pytest.raises(ValueError, match="terminal"):
        combine(plan, state, [{"id": "new"}])


def test_rejects_historical_job_replay():
    plan, state = history()
    with pytest.raises(ValueError, match="historical"):
        combine(plan, state, [{"id": "completed"}])


def test_rejects_changed_source_fingerprint():
    plan, state = history()
    plan["jobs"][0]["config"] = "modified.toml"
    with pytest.raises(ValueError, match="exact_terminal"):
        combine(plan, state, [{"id": "new"}])


def test_rejects_missing_source_state():
    plan, state = history()
    state["jobs"] = {}
    with pytest.raises(ValueError, match="complete"):
        combine(plan, state, [{"id": "new"}])

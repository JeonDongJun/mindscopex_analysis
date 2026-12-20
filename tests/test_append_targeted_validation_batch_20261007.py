import copy

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.append_targeted_validation_batch_20261007 import append_jobs, insert_new_before_pending


def plan():
    return {
        "session_prefix": "targeted1007",
        "adopt_sessions": [],
        "deadline": "2026-10-07T05:30:00+09:00",
        "jobs": [{"id": "old", "config": "frozen.toml"}],
    }


def job(name="new"):
    return {"id": name, "config": name + ".toml", "max_attempts": 1, "decoding": "greedy"}


def test_append_preserves_all_original_jobs_and_controls():
    original = plan()
    before = copy.deepcopy(original)
    result, names = append_jobs(original, [job()])
    assert original == before
    assert result["jobs"][:-1] == original["jobs"]
    assert result["deadline"] == original["deadline"]
    assert names == ["new"]


def test_identical_replay_is_idempotent():
    original, _ = append_jobs(plan(), [job()])
    result, names = append_jobs(original, [job()])
    assert result == original
    assert names == []


def test_existing_job_mutation_rejected():
    changed = job("old")
    with pytest.raises(ValueError, match="frozen"):
        append_jobs(plan(), [changed])


def test_foreign_batch_rejected():
    original = plan()
    original["session_prefix"] = "foreign"
    with pytest.raises(ValueError, match="owned"):
        append_jobs(original, [job()])


def test_repeated_model_execution_rejected():
    incoming = job()
    incoming["max_attempts"] = 2
    with pytest.raises(ValueError, match="once"):
        append_jobs(plan(), [incoming])


def test_non_greedy_protocol_rejected():
    incoming = job()
    incoming["decoding"] = "sampling"
    with pytest.raises(ValueError, match="Greedy"):
        append_jobs(plan(), [incoming])


def owned_state(original):
    return {"session_prefix": "targeted1007", "jobs": {
        j["id"]: {"status": "pending", "fingerprint": fingerprint(j)}
        for j in original["jobs"]}}


def test_insert_only_new_work_before_pending_preserves_original_subsequence():
    original = plan()
    original["jobs"] = [job("running"), job("pending1"), job("pending2")]
    state = owned_state(original)
    state["jobs"]["running"]["status"] = "running"
    before = copy.deepcopy(original)
    result, names = insert_new_before_pending(original, state, [job("causal")])
    assert names == ["causal"]
    assert [j["id"] for j in result["jobs"]] == ["running", "causal", "pending1", "pending2"]
    assert [j for j in result["jobs"] if j["id"] != "causal"] == original["jobs"]
    assert original == before
    assert state["jobs"]["running"]["status"] == "running"


def test_priority_insertion_without_pending_appends_and_is_idempotent():
    original = plan()
    state = owned_state(original)
    state["jobs"]["old"]["status"] = "succeeded"
    result, names = insert_new_before_pending(original, state, [job()])
    assert result["jobs"][-1]["id"] == "new" and names == ["new"]
    same, names = insert_new_before_pending(result, owned_state(result), [job()])
    assert same == result and names == []


def test_priority_cannot_modify_or_remove_original_jobs():
    original = plan()
    state = owned_state(original)
    state["jobs"]["old"]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="original_definition"):
        insert_new_before_pending(original, state, [job()])
    with pytest.raises(ValueError, match="frozen"):
        insert_new_before_pending(original, owned_state(original), [job("old")])

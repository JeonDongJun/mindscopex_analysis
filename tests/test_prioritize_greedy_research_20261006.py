from __future__ import annotations

import copy

import pytest

from experiments.runners.overnight_research import fingerprint
from scripts.prioritize_greedy_research_20261006 import PREFIX, prioritize


def fixture():
    jobs = [{"id": PREFIX + name, "config": name + ".toml"} for name in (
        "behavior_27b_common_c01_8192_retry", "behavior_27b_common_c03_4096",
        "behavior_27b_common_c03_8192_retry", "fresh_l55_transfer",
        "cat_number_amplify", "l55_top24_decompose", "l55_matched_main_anchor",
    )]
    jobs[2]["when"] = {"job": jobs[1]["id"]}
    state = {"jobs": {job["id"]: {"status": "pending", "fingerprint": fingerprint(job)}
                      for job in jobs}}
    state["jobs"][jobs[0]["id"]]["status"] = "running"
    return {"jobs": jobs, "deadline": "2026-10-06T23:00:00+09:00"}, state


def test_reorder_keeps_started_definitions_dependencies_and_original_inputs():
    plan, state = fixture()
    original = copy.deepcopy(plan)
    updated = prioritize(plan, state)
    assert updated["jobs"][0] == plan["jobs"][0]
    assert [job["id"].removeprefix(PREFIX) for job in updated["jobs"]][1:5] == [
        "l55_matched_main_anchor", "l55_top24_decompose", "cat_number_amplify",
        "fresh_l55_transfer",
    ]
    assert {job["id"]: fingerprint(job) for job in plan["jobs"]} == {
        job["id"]: fingerprint(job) for job in updated["jobs"]}
    assert plan == original
    assert prioritize(updated, state) == updated


def test_new_jobs_can_join_and_started_priority_job_is_never_dispatched_twice():
    plan, state = fixture()
    state["jobs"][PREFIX + "l55_matched_main_anchor"]["status"] = "running"
    state["jobs"].pop(PREFIX + "cat_number_amplify")
    updated = prioritize(plan, state)
    assert [job["id"] for job in updated["jobs"][:2]] == [
        PREFIX + "behavior_27b_common_c01_8192_retry", PREFIX + "l55_matched_main_anchor"]
    assert len(updated["jobs"]) == len(plan["jobs"])


def test_rejects_mutating_existing_experiment():
    plan, state = fixture()
    plan["jobs"][0]["config"] = "changed.toml"
    with pytest.raises(ValueError, match="Existing experiment changed"):
        prioritize(plan, state)

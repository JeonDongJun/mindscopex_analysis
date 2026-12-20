import copy

import pytest

from scripts.prepare_opus_behavior_20261007 import candidate_inventory, plan_for


def example():
    return {
        "cases": [
            {"pair_id": "p1", "condition": condition, "correct_answer": gold,
             "primary_type": "premise"}
            for condition, gold in (("trap", "7"), ("clean", "7"), ("counterfactual", "4"))
        ]
    }


def test_pair_inventory():
    assert candidate_inventory(example()) == {"unique_inputs": 3, "paired_scenarios": 1}


@pytest.mark.parametrize("change", ["duplicate", "wrongclean", "samecf", "mixedtype"])
def test_reject_invalid_pair(change):
    asset = copy.deepcopy(example())
    if change == "duplicate":
        asset["cases"].append(asset["cases"][0])
    elif change == "wrongclean":
        asset["cases"][1]["correct_answer"] = "9"
    elif change == "samecf":
        asset["cases"][2]["correct_answer"] = "7"
    else:
        asset["cases"][1]["primary_type"] = "role"
    with pytest.raises(ValueError):
        candidate_inventory(asset)


def test_separate_finite_three_session_plan():
    plan = plan_for([{"id": "new"}], deadline="2026-10-07T15:00:00+09:00")
    assert plan["sessions"] == ["opus1007-a", "opus1007-b", "opus1007-c"]
    assert plan["adopt_sessions"] == []
    assert plan["queue_extension_grace_seconds"] == 0
    assert plan["jobs"] == [{"id": "new"}]


def test_no_empty_or_duplicate_jobs():
    for jobs in ([], [{"id": "x"}, {"id": "x"}]):
        with pytest.raises(ValueError):
            plan_for(jobs, deadline="2026-10-07T15:00:00+09:00")

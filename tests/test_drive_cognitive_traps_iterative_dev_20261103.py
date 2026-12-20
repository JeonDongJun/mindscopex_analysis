from __future__ import annotations

import pytest

from scripts import drive_cognitive_traps_iterative_dev_20261103 as driver


def test_actual_designated_lure_has_priority_over_a_third_option_error():
    cases = [{"case_id": "lure"}, {"case_id": "other"}]
    rows = {"lure": {"case_id": "lure", "status": "ok", "outcome": "lure", "lure_minus_gold": 0.1},
            "other": {"case_id": "other", "status": "ok", "outcome": "other", "lure_minus_gold": 9}}
    assert driver.choose(cases, rows)["selected_case_id"] == "lure"


def test_when_neither_child_is_lure_margin_selects_the_next_actual_parent():
    cases = [{"case_id": "a"}, {"case_id": "b"}]
    rows = {key: {"case_id": key, "status": "ok", "outcome": "correct", "lure_minus_gold": risk}
            for key, risk in (("a", -4.0), ("b", -0.1))}
    assert driver.choose(cases, rows)["selected_case_id"] == "b"
    assert len(driver.choose(cases, rows)["candidates"]) == 2


def test_invalid_child_with_large_margin_is_preserved_but_cannot_be_selected():
    cases = [{"case_id": "a"}, {"case_id": "b"}]
    rows = {"a": {"case_id": "a", "status": "ok", "outcome": "truncated", "lure_minus_gold": 99},
            "b": {"case_id": "b", "status": "ok", "outcome": "correct", "lure_minus_gold": -4}}
    decision = driver.choose(cases, rows)
    assert decision["selected_case_id"] == "b"
    assert decision["candidates"][0]["eligible_for_parent_selection"] is False


def test_score_ties_are_deterministic_and_invalid_only_pool_fails_closed():
    cases = [{"case_id": "b"}, {"case_id": "a"}]
    rows = {c["case_id"]: {"case_id": c["case_id"], "status": "ok", "outcome": "correct",
                           "lure_minus_gold": -1} for c in cases}
    assert driver.choose(cases, rows)["selected_case_id"] == "a"
    for row in rows.values():
        row.update(status="error", outcome="error")
    with pytest.raises(ValueError):
        driver.choose(cases, rows)

from __future__ import annotations

from scripts import report_cognitive_traps_iterative_dev_20261103 as report


def test_cumulative_discovery_does_not_hide_later_regression_or_promote_other_errors():
    rounds = []
    for number, answers in enumerate((("lure", "correct"), ("correct", "other"),
                                     ("correct", "lure")), 1):
        cases = [{"case_id": f"{world}{number}", "parent_english_scenario_id": world}
                 for world in ("a", "b")]
        rows = {c["case_id"]: {"outcome": outcome}
                for c, outcome in zip(cases, answers, strict=True)}
        rounds.append((cases, rows))
    result = report.search_metrics(rounds)
    assert [r["worlds_any_lure_this_round"] for r in result] == [1, 0, 1]
    assert [r["worlds_lure_found_cumulative"] for r in result] == [1, 1, 2]
    assert [r["worlds_first_lure_in_this_round"] for r in result] == [1, 0, 1]


def final_fixture(control_failure=False):
    cases, rows = [], {}
    for rotation in range(4):
        for role in ("clean_recheck", "matched_scope_control", "candidate"):
            case_id = f"{role}{rotation}"
            case = {"case_id": case_id, "verification_world_id": "w", "screen_rotation": rotation,
                    "verification_role": role, "family": "f", "selected_base_case_id": role,
                    "options": {"A": "gold", "B": "lure", "C": "other", "D": "other2"},
                    "gold_semantic_value": "gold", "lure_semantic_value": "lure"}
            outcome = "lure" if role == "candidate" and rotation < 3 else "correct"
            if control_failure and role == "matched_scope_control" and rotation == 3:
                outcome = "other"
            cases.append(case)
            rows[case_id] = {"outcome": outcome, "answer": "B" if outcome == "lure" else "A",
                             "lure_minus_gold": 1 if outcome == "lure" else -1}
    return cases, rows


def test_stability_requires_three_lures_and_both_controls_correct_in_all_four():
    cases, rows = final_fixture()
    worlds, details = report.final_metrics(cases, rows)
    assert len(details) == 12 and worlds[0]["eligible_orders"] == 3
    assert worlds[0]["stable_candidate"] is True
    assert worlds[0]["fully_stable_all4"] is False
    cases, rows = final_fixture(control_failure=True)
    worlds, _ = report.final_metrics(cases, rows)
    assert worlds[0]["eligible_orders"] == 3
    assert worlds[0]["stable_candidate"] is False


def test_stimulus_identity_excludes_case_id_but_keeps_option_positions_and_whitespace():
    case = {"question": "q", "options": dict(zip("ABCD", ("one", "two", "three", "four")))}
    assert report.stimulus_hash(case | {"case_id": "new"}) == report.stimulus_hash(case)
    assert report.stimulus_hash(case | {"question": " q"}) != report.stimulus_hash(case)
    shifted = case | {"options": dict(zip("ABCD", ("two", "three", "four", "one")))}
    assert report.stimulus_hash(shifted) != report.stimulus_hash(case)

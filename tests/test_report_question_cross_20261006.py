from scripts.render_overnight_report import question_cross_section


def run():
    rows = [{
        "case_id": f"case{p}", "arm": "suppress", "report_scope": "factorial36",
        "lexical_condition": "radioactive_isotope", "initial_state": "already_dead",
        "target_role": "dead_probability", "fraction": 1.0, "poison_probability_percent": p,
        "baseline_label": "correct", "after_label": "correct" if p != 75 else "other",
        "edit_nonzero": True, "random_active_matched": 2, "random_active_unavailable": 1,
    } for p in (25, 50, 75)]
    return {"summary": {"evaluation_role": "development_question_target_cross_diagnostic"},
            "question_cross_matrix": rows}


def test_question_targets_group_same_facts_and_separate_foils_from_lures():
    text = question_cross_section(run())
    assert "3/3 → 2/3" in text and "0 / 1" in text
    assert "6/9" in text and "방사성 동위원소" in text and "사망 확률" in text
    assert "관찰로 검증한 함정답이 아닙니다" in text and "한 문제군" in text


def test_duplicate_or_missing_probability_grid_is_not_aggregated_as_independent_cases():
    record = run()
    record["question_cross_matrix"].append(record["question_cross_matrix"][0].copy())
    assert "3/3 → 2/3" not in question_cross_section(record)
    record = run()
    record["question_cross_matrix"].pop()
    assert "2/2 →" not in question_cross_section(record)


def test_only_primary_main_arms_and_declared_question_scope_are_reported():
    record = run()
    for row in record["question_cross_matrix"]:
        row["arm"] = "random_direction_19101"
    assert "3/3 →" not in question_cross_section(record)
    record["summary"]["evaluation_role"] = "development"
    assert question_cross_section(record) == ""

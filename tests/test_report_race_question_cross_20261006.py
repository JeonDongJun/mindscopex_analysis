from scripts.render_overnight_report import race_question_cross_section


def record():
    rows = []
    for bank in ("role__positive_prefix_12", "role__positive_prefix_24", "role__all_positive_31"):
        for fraction in (0.5, 1.0):
            for scope, size in (("factorial18", 18), ("source_bridge2", 2),
                                ("event_safety4", 4), ("arithmetic4", 4)):
                for index in range(size):
                    bridge = scope == "source_bridge2" and index == 0
                    rows.append({
                        "case_id": f"{scope}_{index}", "arm": "suppress",
                        "feature_bank": bank, "fraction": fraction, "report_scope": scope,
                        "baseline_valid_complete": True, "after_valid_complete": True,
                        "baseline_label": "lure" if bridge else "correct",
                        "after_label": "correct", "edit_nonzero": True,
                        "designated_foil_is_behaviorally_validated_lure": bridge,
                        "random_active_matched": 2, "random_active_unavailable": 1,
                    })
    return {"summary": {"evaluation_role": "posthoc_development_race_question_cross_diagnostic"},
            "race_question_cross_audit": {"status": "passed"},
            "race_question_cross_matrix": rows}


def test_race_sections_keep_all_six_conditions_and_question_scope_limits():
    text = race_question_cross_section(record())
    assert "18/18 → 18/18" in text and "1/2 → 2/2" in text
    assert "36/54" in text and "기권·재추월" in text
    assert "가설상 오답" in text and "알려진 경주 한 문제군" in text


def test_failed_incomplete_or_duplicate_main_arms_cannot_be_pooled():
    for failure in ("missing", "duplicate", "failed_audit"):
        run = record()
        if failure == "missing":
            run["race_question_cross_matrix"].pop()
        elif failure == "duplicate":
            run["race_question_cross_matrix"].append(run["race_question_cross_matrix"][0])
        else:
            run["race_question_cross_audit"]["status"] = "failed"
        text = race_question_cross_section(run)
        assert "부분 결과는 합산하지 않습니다" in text and "1/2 → 2/2" not in text


def test_truncated_numeric_labels_are_not_scored_correct_or_lure_rescues():
    run = record()
    for row in run["race_question_cross_matrix"]:
        if row["case_id"] in ("arithmetic4_0", "source_bridge2_0"):
            row["after_valid_complete"] = False
    text = race_question_cross_section(run)
    assert "4/4 → 3/4" in text and "1/2 → 1/2" in text
    assert "1/2 → 2/2" not in text


def test_unrelated_role_does_not_display_race_results():
    run = record()
    run["summary"]["evaluation_role"] = "heldout"
    assert race_question_cross_section(run) == ""

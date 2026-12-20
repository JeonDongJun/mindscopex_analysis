from scripts.render_overnight_report import main_norm_reduction_section


def record():
    refs, rows = [], []
    for fid, fraction in ((80014, 0.88), (35159, 0.96), (22431, 0.98)):
        refs.append({
            "excluded_feature_id": fid, "fraction": fraction,
            "actual_relative_norm_gap": 0.0005, "reference_raw_text": "50",
            "target_raw_text": "0", "effect_interpretation_allowed": True,
        })
        for scope, size in (("factorial36", 36), ("source_bridge2", 2), ("arithmetic10", 10)):
            for index in range(size):
                trap = scope == "source_bridge2" and index == 0
                rows.append({
                    "case_id": f"{scope}_{index}", "arm": "suppress", "fraction": fraction,
                    "report_scope": scope, "baseline_valid_complete": True,
                    "after_valid_complete": True, "baseline_label": "lure" if trap else "correct",
                    "after_label": "correct", "edit_nonzero": True,
                    "random_active_matched": 0, "random_active_unavailable": 3,
                })
    return {
        "summary": {"evaluation_role": "posthoc_development_MAIN_norm_reduction"},
        "MAIN_norm_reduction_audit": {"status": "passed", "norm_comparisons": refs},
        "MAIN_norm_reduction_matrix": rows,
    }


def test_complete_norm_comparison_separates_scope_and_active_count():
    text = main_norm_reduction_section(record())
    assert "1/2 → 2/2" in text and "36/36 → 36/36" in text
    assert "0/108" in text and "0/6" in text
    assert "23개" in text and "22개" in text and "47문항" in text
    assert "0.0500%" in text and "비교 가능" in text


def test_partial_duplicate_and_failed_audit_never_pool_main_results():
    for mutate in (lambda v: v["MAIN_norm_reduction_matrix"].pop(),
                   lambda v: v["MAIN_norm_reduction_matrix"].append(
                       v["MAIN_norm_reduction_matrix"][0].copy()),
                   lambda v: v["MAIN_norm_reduction_audit"].update(status="failed")):
        value = record()
        mutate(value)
        text = main_norm_reduction_section(value)
        assert "부분 결과는 합산하지 않습니다" in text
        assert "1/2 → 2/2" not in text


def test_failed_norm_gate_retains_raw_answer_but_never_allows_interpretation():
    value = record()
    for ref in value["MAIN_norm_reduction_audit"]["norm_comparisons"]:
        ref.update(actual_relative_norm_gap=0.02, effect_interpretation_allowed=False)
    text = main_norm_reduction_section(value)
    assert "2.0000%" in text and "해석 보류" in text
    assert "비교 가능" not in text and "1/2 → 2/2" in text


def test_invalid_answer_is_preserved_as_harm_and_other_roles_are_not_matched():
    value = record()
    for row in value["MAIN_norm_reduction_matrix"]:
        if row["report_scope"] == "arithmetic10" and row["case_id"].endswith("_0"):
            row.update(after_valid_complete=False, after_label="correct")
    assert "10/10 → 9/10" in main_norm_reduction_section(value)
    value["summary"]["evaluation_role"] = "heldout"
    assert main_norm_reduction_section(value) == ""

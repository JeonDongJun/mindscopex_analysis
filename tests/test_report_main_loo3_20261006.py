from scripts.render_overnight_report import main_loo3_section


def record():
    rows = []
    for fid in (80014, 35159, 22431):
        for scope, size in (("factorial36", 36), ("source_bridge2", 2), ("arithmetic10", 10)):
            for fraction in (0.5, 1.0):
                for index in range(size):
                    trap = scope == "source_bridge2" and index == 0
                    rows.append({
                        "case_id": f"{scope}_{index}", "arm": "suppress",
                        "feature_bank": f"cat24__leave_out_{fid}", "report_scope": scope,
                        "fraction": fraction, "baseline_valid_complete": True,
                        "after_valid_complete": True,
                        "baseline_label": "lure" if trap else "correct",
                        "after_label": "correct", "edit_nonzero": True,
                        "random_active_matched": 0, "random_active_unavailable": 3,
                    })
    return {
        "summary": {"evaluation_role": "posthoc_development_protocol_matched_loo"},
        "MAIN_LOO3_audit": {"status": "passed", "matched_full24_parent": {
            "status": "matched", "prompt_token_and_raw_baseline_identity": True}},
        "MAIN_LOO3_matrix": rows,
    }


def test_complete_loo3_report_preserves_denominators_and_confounds():
    text = main_loo3_section(record())
    assert "1/2 → 2/2" in text and "36/36 → 36/36" in text
    assert "0/108" in text and "0/6" in text
    assert "구성과 수정량이 함께" in text and "최소 핵심" in text
    assert "입력 토큰·기본 응답 일치 확인" in text


def test_missing_duplicate_and_extra_main_rows_are_not_selectively_pooled():
    for mutate in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0].copy())):
        value = record()
        mutate(value["MAIN_LOO3_matrix"])
        text = main_loo3_section(value)
        assert "부분 결과는 합산하지 않습니다" in text
        assert "1/2 → 2/2" not in text


def test_failures_are_kept_as_harms_and_parent_comparison_requires_identity():
    value = record()
    for row in value["MAIN_LOO3_matrix"]:
        if row["report_scope"] == "arithmetic10" and row["case_id"].endswith("_0"):
            row.update(after_valid_complete=False, after_label="correct")
    parent = value["MAIN_LOO3_audit"]["matched_full24_parent"]
    parent["prompt_token_and_raw_baseline_identity"] = False
    text = main_loo3_section(value)
    assert "10/10 → 9/10" in text
    assert "아직 확인되지 않았습니다" in text
    assert "입력 토큰·기본 응답 일치 확인" not in text


def test_unrelated_role_is_not_loo_evidence():
    value = record()
    value["summary"]["evaluation_role"] = "heldout"
    assert main_loo3_section(value) == ""

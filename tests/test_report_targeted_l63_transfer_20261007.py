import copy

import pytest

from scripts import report_targeted_l63_transfer_20261007 as report


def bundle():
    cases = [
        {"case_id": str(i), "primary_type": "premise", "condition": "trap",
         "transfer_scope": "typepilot_whole_family_held_development",
         "question": "Literal <input>", "prompt": "Literal <input>", "correct_answer": "7"}
        for i in range(3)
    ]
    rows, attempts = [], []
    for i, case in enumerate(cases):
        for arm in report.auditor.science.ARMS:
            label = "other" if i == 0 else "correct"
            edit, calls, status = 0.0, 1, "completed"
            if arm == "fixed_bank":
                label = "correct" if i in (0, 2) else "invalid"
                edit = 3.0 if i < 2 else 0.0
                if i == 2:
                    calls, status = 0, "aliased"
            rows.append({"case_id": case["case_id"], "arm": arm,
                         "answer_label": label, "answer": "7" if label == "correct" else "4",
                         "actual_edit_l2": edit, "generation_calls": calls})
            attempts.append({"case_id": case["case_id"], "arm": arm, "status": status})
    asset = {"cases": cases, "fixed_bank": {"feature_ids": list(range(8))},
             "alpha": 1.25, "layer_zero_based": 63}
    return {"asset": asset, "rows": rows, "attempts": attempts}


def test_correcting_preserving_damaging_and_alias_are_separate():
    data = report.counts([bundle()])
    row = next(r for r in data["counts"] if r["arm"] == "fixed_bank")
    assert data["unique_inputs"] == 3
    assert row["planned_inputs"] == row["available_inputs"] == 3
    assert row["baseline_correct"] == row["intervention_correct"] == 2
    assert row["active_rescues"] == row["correct_damaged"] == 1
    assert row["active_inputs"] == row["actual_generations"] == 2
    assert row["aliases"] == row["invalid_or_truncated"] == 1


def test_unavailable_is_not_inferred_wrong_or_zero_norm():
    item = bundle()
    item["rows"] = [r for r in item["rows"]
                    if (r["case_id"], r["arm"]) != ("0", "fixed_bank")]
    next(a for a in item["attempts"]
         if (a["case_id"], a["arm"]) == ("0", "fixed_bank"))["status"] = "unavailable"
    data = report.counts([item])
    row = next(r for r in data["counts"] if r["arm"] == "fixed_bank")
    assert row["available_inputs"] == 2 and row["unavailable_inputs"] == 1
    assert row["active_rescues"] == 0


def test_duplicate_case_cannot_become_new_question():
    item = bundle()
    with pytest.raises(ValueError):
        report.counts([item, copy.deepcopy(item)])


def test_different_bank_or_strength_is_not_pooled():
    first, second = bundle(), bundle()
    for c in second["asset"]["cases"]:
        c["case_id"] += "new"
    for row in second["rows"] + second["attempts"]:
        row["case_id"] += "new"
    second["asset"]["alpha"] = 2.0
    with pytest.raises(ValueError):
        report.counts([first, second])


def test_view_is_escaped_and_has_no_probability_claim():
    data = report.counts([bundle()])
    rendered = report.view(data)
    assert "Literal &lt;input&gt;" in rendered
    assert "일반 계산" not in rendered  # this fixture contains no arithmetic stratum
    assert "완료 1/4" in rendered
    assert "숫자 출력 편향" in rendered


def test_empty_completed_set_has_zero_denominator():
    data = report.counts([])
    assert data == {"unique_inputs": 0, "counts": [], "examples": [], "completed_chunks": 0}

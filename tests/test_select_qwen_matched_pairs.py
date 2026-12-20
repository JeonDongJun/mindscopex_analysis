from scripts.select_qwen_matched_pairs import (
    pair_decisions,
    selected_dataset,
)


def _dataset() -> dict:
    return {
        "dataset_id": "candidates",
        "cases": [
            {
                "case_id": "a_trap",
                "pair_id": "a",
                "semantic_id": "crosses",
                "family": "months",
                "condition": "trap",
            },
            {
                "case_id": "a_clean",
                "pair_id": "a",
                "semantic_id": "crosses",
                "family": "months",
                "condition": "clean",
            },
            {
                "case_id": "b_trap",
                "pair_id": "b",
                "semantic_id": "does_not_cross",
                "family": "race",
                "condition": "trap",
            },
            {
                "case_id": "b_clean",
                "pair_id": "b",
                "semantic_id": "does_not_cross",
                "family": "race",
                "condition": "clean",
            },
        ],
    }


def test_pair_decisions_apply_strict_signed_threshold() -> None:
    margins = [
        {"case_id": "a_trap", "choice_margin": 0.8, "preferred_answer": "lure"},
        {"case_id": "a_clean", "choice_margin": -0.7, "preferred_answer": "correct"},
        {"case_id": "b_trap", "choice_margin": 0.9, "preferred_answer": "lure"},
        {"case_id": "b_clean", "choice_margin": 0.2, "preferred_answer": "lure"},
    ]
    decisions = pair_decisions(_dataset(), margins, threshold=0.5)

    assert [row["selected"] for row in decisions] == [True, False]
    assert decisions[0]["contrast"] == 1.5


def test_selected_dataset_keeps_both_cases_and_evidence() -> None:
    decisions = [
        {
            "pair_id": "a",
            "selected": True,
            "threshold": 0.5,
            "trap_margin": 0.8,
            "clean_margin": -0.7,
            "contrast": 1.5,
        }
    ]
    result = selected_dataset(_dataset(), decisions, dataset_id="selected")

    assert result["dataset_id"] == "selected"
    assert result["n_pairs"] == 1
    assert result["n_cases"] == 2
    assert result["family_counts"] == {"months": 2}
    assert result["cases"][0]["case_id"] == "selected__a_trap"
    assert result["cases"][0]["source_case_id"] == "a_trap"
    assert all("choice_margin_evidence" in row for row in result["cases"])

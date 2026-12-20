"""Presentation evidence gates/counts only; never GPU or external writes."""

from __future__ import annotations

import copy

import pytest

from scripts import export_local_jacobian_presentation_20261007 as exporter


@pytest.fixture
def fixture():
    cases = [
        {
            "case_id": "pair_trap",
            "condition": "trap",
            "question": "Trap?",
            "prompt": "Trap? Answer:",
            "correct_answer": "7",
            "lure_answer": "3",
        },
        {
            "case_id": "pair_clean",
            "condition": "clean",
            "question": "Clean?",
            "prompt": "Clean? Answer:",
            "correct_answer": "7",
            "lure_answer": "3",
        },
    ]
    asset = {
        "cases": cases,
        "source_OFF_rows": {
            "pair_trap": {"answer": "10", "answer_label": "other"},
            "pair_clean": {"answer": "7", "answer_label": "correct"},
        },
        "observed_wrong_answer": "10",
    }
    endpoint = {
        "status": "available_observed_wrong_minus_correct_first_token",
        "endpoints": {
            "observed_wrong": {"answer": "10", "token_ids": [16, 15], "first_token_id": 16},
            "correct": {"answer": "7", "token_ids": [22], "first_token_id": 22},
        },
    }
    row = {
        "case_id": "pair_trap",
        "status": "local_diagnostic_available",
        "baseline_generation_calls": 1,
        "probe_forward_calls": 10,
        "backward_calls": 1,
        "endpoint": endpoint,
        "attribution": {
            "features": [{"feature_id": 99, "decoder_direction_derivative": 1.0}],
            "physical_banks": {"K8": {"active_features": [{"feature_id": 99}]}},
        },
        "finite_edits": [
            {
                "arm": "K8",
                "step": 0.01,
                "quantized_both_noop": False,
                "plus_actual_logit_gap_change": -0.2,
                "minus_actual_logit_gap_change": 0.2,
                "plus_actual_delta_linear_prediction": -0.1,
                "minus_actual_delta_linear_prediction": 0.1,
                "plus_actual_l2": 0.1,
                "minus_actual_l2": 0.1,
                "plus_sign_agrees": True,
                "minus_sign_agrees": True,
            }
        ],
    }
    other = {
        "case_id": "pair_clean",
        "status": "unavailable_exact_native_gradient_replay",
        "baseline_generation_calls": 1,
        "probe_forward_calls": 2,
        "backward_calls": 0,
    }
    audit = {
        "status": exporter.FULL_STATUS,
        "technical_completed": True,
        "n_available_diagnostics": 1,
        "n_unavailable_diagnostics": 1,
        "run_name": "real_diagnostic",
        "archive_sha256": "a" * 64,
    }
    return audit, asset, [row, other]


def test_one_available_one_unavailable_are_both_visible(fixture):
    result = exporter.presentation_data(*fixture)
    assert result["counts"]["inputs_total"] == 2
    assert result["counts"]["available_inputs"] == result["counts"]["unavailable_inputs"] == 1
    assert len(result["case_rows"]) == 2
    assert result["case_rows"][0]["observed_OFF_answer_label"] == "other"
    assert result["case_rows"][1]["available"] is False
    assert result["FULL_verified"] is True


def test_first_numeric_token_not_whole_10_or_theoretical3(fixture):
    result = exporter.presentation_data(*fixture)
    endpoint = result["endpoint_explanation"]
    assert endpoint["observed_wrong_whole_answer"] == "10"
    assert endpoint["correct_whole_answer"] == "7"
    assert endpoint["designated_foil"] == "3"
    assert endpoint["whole_answer_probability_measured"] is False
    assert endpoint["first_digit_example_is_explanatory_not_a_new_tokenizer_measurement"] is True
    assert result["case_rows"][0]["endpoint"]["endpoints"]["observed_wrong"]["first_token_id"] == 16


def test_realized_changes_and_signs_are_counts_not_accuracy(fixture):
    result = exporter.presentation_data(*fixture)
    counts = result["counts"]
    assert (
        counts["finite_edits_total"]
        == counts["sign_comparable_edits"]
        == counts["sign_agreement_edits"]
        == 2
    )
    assert counts["wrong_first_token_gap_decreased_edits"] == 1
    assert result["finite_edit_rows"][0]["active_removed_features_in_full_bank"] == 1
    assert "8" not in str(result["finite_edit_rows"][0]["active_removed_features_in_full_bank"])
    assert any("정확도" in note for note in result["presentation_limits"])


@pytest.mark.parametrize("kind", ["state_noop", "score_unchanged", "prediction_zero"])
def test_zero_evidence_not_inflated_into_sign_agreement(fixture, kind):
    record = fixture[2][0]["finite_edits"][0]
    if kind == "state_noop":
        record["plus_actual_l2"] = record["minus_actual_l2"] = 0
        record["quantized_both_noop"] = True
    elif kind == "score_unchanged":
        record["plus_actual_logit_gap_change"] = record["minus_actual_logit_gap_change"] = 0
    else:
        record["plus_actual_delta_linear_prediction"] = record[
            "minus_actual_delta_linear_prediction"
        ] = 0
    result = exporter.presentation_data(*fixture)
    assert result["counts"]["sign_comparable_edits"] == 0
    assert result["counts"]["sign_agreement_edits"] == 0
    assert all(row["sign_agrees_when_comparable"] is None for row in result["finite_edit_rows"])


def test_both_unavailable_are_zero_not_missing(fixture):
    audit, asset, rows = fixture
    audit["n_available_diagnostics"], audit["n_unavailable_diagnostics"] = 0, 2
    rows[0] = {
        "case_id": "pair_trap",
        "status": "unavailable_exact_native_gradient_replay",
        "baseline_generation_calls": 1,
        "probe_forward_calls": 1,
        "backward_calls": 0,
    }
    result = exporter.presentation_data(audit, asset, rows)
    assert result["counts"]["unavailable_inputs"] == 2
    assert result["counts"]["finite_edits_total"] == 0
    assert result["finite_edit_rows"] == []
    assert len(result["case_rows"]) == 2


@pytest.mark.parametrize("mutation", ["not_FULL", "incomplete", "drop_case", "change_counts"])
def test_report_cannot_be_made_from_partial_or_changed_denominators(fixture, mutation):
    audit, asset, rows = copy.deepcopy(fixture)
    if mutation == "not_FULL":
        audit["status"] = "summary_only"
    elif mutation == "incomplete":
        audit["technical_completed"] = False
    elif mutation == "drop_case":
        rows.pop()
    else:
        audit["n_available_diagnostics"] = 2
    with pytest.raises(ValueError):
        exporter.presentation_data(audit, asset, rows)


def test_export_requires_audit_first_before_any_source_or_output_write(monkeypatch, tmp_path):
    attempted = []
    run = tmp_path / "results/runs/unfinished"
    run.mkdir(parents=True)

    def reject(*_args, **_kwargs):
        attempted.append("FULL_audit")
        raise ValueError("No FULL archive")

    monkeypatch.setattr(exporter.auditor, "audit_run", reject)
    with pytest.raises(ValueError, match="No FULL"):
        exporter.export_run(run, root=tmp_path, output_dir="results/analysis/presentation/new")
    assert attempted == ["FULL_audit"]
    assert not (tmp_path / "results/analysis").exists()

"""Native CPU FULL fixtures and presentation-only endpoint/selection safeguards."""

import copy
import json
import tomllib

import pytest

from scripts import export_targeted_j_guided_dose_presentation_20261007 as exporter
from tests import test_targeted_j_guided_disc_dose as fixtures

actual_j_full = fixtures.actual_j_full
actual_dose_full = fixtures.actual_dose_full


def endpoint(wrong=16, correct=22):
    return {"observed_wrong": {"first_token_id": wrong}, "correct": {"first_token_id": correct}}


def head_row(argmax=16):
    return {
        "first_head_logits": {
            "correct_first_token_id": 22,
            "global_argmax_token_id": argmax,
            "global_max_logit": 24.375,
            "correct_first_logit": 21.625,
            "global_argmax_tie_count": 1,
        }
    }


def test_only_observed_wrong_first_token_argmax_establishes_gap():
    value = exporter.head_values(head_row(), endpoint())
    assert value["wrong_first1_minus_gold7_known"] is True
    assert value["wrong_first1_minus_gold7"] == 2.75
    assert value["whole_answer_probability"] is False
    assert value["designated_foil3_not_used_as_wrong1_proxy"] is True


@pytest.mark.parametrize("argmax", [18, 22, 99])
def test_foil_or_gold_or_other_argmax_does_not_fabricate_wrong_token_logit(argmax):
    value = exporter.head_values(head_row(argmax), endpoint())
    assert value["wrong_first1_minus_gold7_known"] is False
    assert value["wrong_first1_minus_gold7"] is None


def test_unavailable_head_and_changed_gold_endpoint_remain_unavailable_or_rejected():
    assert exporter.head_values(None, endpoint())["wrong_first1_minus_gold7"] is None
    with pytest.raises(ValueError, match="gold_endpoint_changed"):
        exporter.head_values(head_row(), endpoint(correct=23))


@pytest.fixture(scope="module")
def actual_presentation(actual_dose_full):
    root, run, _, _ = actual_dose_full
    proof = exporter.auditor.audit_run(run, root=root, checkpoint="cpu_toy_only")
    config = tomllib.loads((run / "config.toml").read_text())
    asset, _ = exporter.auditor.load_inputs(config, root=root)
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    attempts = json.loads((run / "artifacts/attempt_ledger.json").read_bytes())
    # Upstream CPU fixture intentionally uses a toy tokenizer. Adapt only this
    # in-memory presentation fixture's explanatory endpoint to its native IDs;
    # never alter the source/archive/proof or claim it is the actual 27B result.
    asset = copy.deepcopy(asset)
    native_head = rows[0]["first_head_logits"]
    asset["reference_asset"]["J_source_diagnostic"]["endpoint"]["endpoints"] = endpoint(
        wrong=native_head["global_argmax_token_id"], correct=native_head["correct_first_token_id"]
    )
    return root, run, proof, config, asset, rows, attempts


def test_actual_cpu_full_denominators_old_references_and_sealed_selection(actual_presentation):
    root, run, proof, config, asset, rows, attempts = actual_presentation
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    data = exporter.presentation_data(
        proof,
        config,
        asset,
        rows,
        attempts,
        workflow={
            "original_controller_status": "failed",
            "original_status_modified": False,
        },
    )
    assert data["FULL_verified"] and data["technical_protocol_completed"]
    assert data["counts"]["unique_inputs"] == 2
    assert data["counts"]["condition_slots"] == 44
    assert data["counts"]["actual_native_generations"] == proof["n_generated_conditions"]
    assert data["counts"]["older1p25_reference_slots"] == 8
    assert data["counts"]["reference_generation_calls"] == 0
    assert all(r["generation_calls_in_this_dose_experiment"] == 0 for r in data["reference_rows"])
    assert data["fixed_grid_selection"] == proof["sealed_receipt"]["selection"]
    assert data["workflow"]["original_controller_status"] == "failed"
    assert data["new_model_generation_calls"] == 0
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "mutation", ["status", "restoration", "selection", "sampling", "duplicate"]
)
def test_presentation_cannot_weaken_full_or_seal(actual_presentation, mutation):
    _, _, proof, config, asset, rows, attempts = copy.deepcopy(actual_presentation)
    if mutation == "status":
        proof["status"] = "failed"
    elif mutation == "restoration":
        proof["restoration_passed"] = False
    elif mutation == "selection":
        proof["sealed_receipt"]["selection"]["selected_alpha"] = 999.0
    elif mutation == "sampling":
        config["generation"]["do_sample"] = True
    else:
        rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, config, asset, rows, attempts, workflow={})


def test_cpu_fixture_endpoint_mismatch_is_not_silently_relaxed(actual_dose_full):
    root, run, _, _ = actual_dose_full
    with pytest.raises(ValueError, match="gold_endpoint_changed"):
        exporter.read_actual(run, root=root, checkpoint="cpu_toy_only")


def test_presentation_output_is_new_immutable_and_source_unmodified(actual_presentation, tmp_path):
    _, run, proof, config, asset, rows, attempts = actual_presentation
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    data = exporter.presentation_data(proof, config, asset, rows, attempts, workflow={})
    # Short fixture root avoids Windows MAX_PATH; repository export paths are
    # naturally much shorter than pytest's descriptive per-test directory.
    root = tmp_path.parent
    saved = exporter.save_export(data, root=root)
    assert len(saved) == 5
    assert exporter.save_export(data, root=root) == saved
    assert json.loads(__import__("pathlib").Path(saved[-1]).read_bytes()) == proof["sealed_receipt"]
    assert before == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="Dedicated_presentation"):
        exporter.save_export(data, root=tmp_path, output_root="results/runs/source")

import copy
import json

import pytest

from scripts import export_targeted_whole_clean_patch_20261007 as exporter


def recipe(layer=47, unavailable=False):
    cases = [{"case_id": condition, "condition": condition, "split": "discovery",
              "question": "Same facts. Target question?", "prompt": "same\nAnswer:",
              "correct_answer": "7"} for condition in ("trap", "clean")]
    rows, attempts = [], []
    for case in cases:
        for arm in exporter.ARMS:
            missing = unavailable and case["condition"] == "clean" and arm == "RD_19103"
            attempts.append({"case_id": case["case_id"], "arm": arm,
                             "status": "unavailable" if missing else "completed"})
            if missing:
                continue
            answer = "10" if case["condition"] == "trap" else "7"
            if layer == 63 and arm == "opposite_pair_state":
                answer = "7" if case["condition"] == "trap" else "10"
            rows.append({"case_id": case["case_id"], "arm": arm, "generation_calls": 1,
                         "answer": answer, "answer_label": "correct" if answer == "7" else "other",
                         "raw_text": answer + "<|im_end|>", "valid_complete_answer": True,
                         "hit_max_tokens": False, "actual_edit_l2": 0.0 if arm in
                         {"baseline", "identity"} else 12.0, "h0_sha256": "own",
                         "observed_post_sha256": "donor"})
    proof = {key: True for key in (
        "technical_completed", "causal_protocol_gate", "identity_passed", "source_replay_passed",
        "source_weight_identity_passed", "restoration_passed", "FULL_all_member_hashes_verified")}
    proof.update(status=exporter.STATUS, layer_zero_based=layer, run_name="patch",
                 run_directory="results/runs/patch", archive_sha256="a" * 64,
                 layer_role="final_block_readout_positive_control" if layer == 63 else
                 "upstream_paired_state_diagnostic",
                 counts={"cases": 2, "baselines": 2, "interventions": len(rows) - 2,
                         "planned_conditions": 12, "unavailable": 12 - len(rows)})
    asset = {"cases": cases, "layer_zero_based": layer, "source_code_sha256": {},
             "donor_case_ids": {"trap": "clean", "clean": "trap"}}
    return proof, asset, rows, attempts


def test_twelve_planned_slots_not_twelve_questions_or_replications():
    data = exporter.presentation_data(*recipe())
    assert data["unique_inputs"] == 2 and data["semantic_families"] == 1
    assert data["planned_conditions"] == data["actual_native_generations"] == 12
    assert not data["deployable_steering_established"]
    assert data["new_model_generation_calls"] == 0


def test_unavailable_random_control_retains_the_original_denominator():
    data = exporter.presentation_data(*recipe(unavailable=True))
    assert data["planned_conditions"] == 12 and data["actual_native_generations"] == 11
    assert data["unavailable_conditions"] == 1
    assert sum(r["status"] == "unavailable" for r in data["conditions"]) == 1


@pytest.mark.parametrize("mutation", [
    "partial", "bad_gate", "layer_bool", "duplicate", "extra_call", "missing_donor",
    "missing_identity", "float_counts", "held_fit",
])
def test_no_unaudited_partial_or_repeated_evidence(mutation):
    proof, asset, rows, attempts = recipe()
    if mutation == "partial":
        proof["status"] = "partial"
    elif mutation == "bad_gate":
        proof["source_replay_passed"] = False
    elif mutation == "layer_bool":
        proof["layer_zero_based"] = True
    elif mutation == "duplicate":
        attempts[-1] = copy.deepcopy(attempts[0])
    elif mutation == "extra_call":
        rows[0]["generation_calls"] = 2
    elif mutation in {"missing_donor", "missing_identity"}:
        arm = "opposite_pair_state" if mutation == "missing_donor" else "identity"
        rows[:] = [r for r in rows if not (r["case_id"] == "trap" and r["arm"] == arm)]
    elif mutation == "float_counts":
        proof["counts"]["planned_conditions"] = 12.0
    else:
        asset["cases"][0]["split"] = "heldout"
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, asset, rows, attempts)


def test_final_layer_direct_readout_and_donor_dependency_are_explicit():
    data = exporter.presentation_data(*recipe(63))
    document, readme = exporter.landing([{**data, "export_name": "original.json"}])
    assert "63층 · 직접 출력 대조" in document
    assert "10 → 7" in document and "7 → 10" in document
    assert "대조의 상태가 필요" in document
    assert "SAE" in readme and "불가능" in readme


def test_invalid_and_truncated_actual_outputs_are_displayed_not_corrected():
    proof, asset, rows, attempts = recipe()
    rows[2].update(answer="", answer_label="invalid", valid_complete_answer=False)
    rows[3].update(answer="7", answer_label="truncated", valid_complete_answer=False,
                   hit_max_tokens=True)
    data = exporter.presentation_data(proof, asset, rows, attempts)
    document, _ = exporter.landing([{**data, "export_name": "source.json"}])
    assert "출력 오류" in document and "길이 제한" in document
    assert data["actual_native_generations"] == 12


def test_saved_export_is_immutable_and_no_model_operation(tmp_path):
    data = exporter.presentation_data(*recipe())
    paths = exporter.save_export([data], root=tmp_path)
    output = tmp_path / exporter.OUTPUT
    original = next(output.glob("*.json"))
    before = original.read_bytes()
    assert json.loads(before)["existing_scientific_proof"]["status"] == exporter.STATUS
    assert all("presentation" in path for path in paths)
    exporter.save_export([data], root=tmp_path)
    assert original.read_bytes() == before
    original.write_bytes(b"{}")
    with pytest.raises(ValueError, match="immutable"):
        exporter.save_export([data], root=tmp_path)


def test_duplicate_layer_is_not_independent_evidence():
    data = {**exporter.presentation_data(*recipe()), "export_name": "source.json"}
    with pytest.raises(ValueError, match="same_layer"):
        exporter.landing([data, data])


def test_no_run_default_is_waiting_and_writes_nothing(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(exporter, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["exporter"])
    exporter.main()
    assert json.loads(capsys.readouterr().out)["status"] == "waiting_no_FULL_patch_runs"
    assert not list(tmp_path.iterdir())

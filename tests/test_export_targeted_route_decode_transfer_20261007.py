"""Pure descriptive transfer export; numerical authority remains the frozen auditor."""

import copy
import json

import pytest

from scripts import export_targeted_route_decode_transfer_20261007 as exporter


def fixture():
    cases = [{"case_id": condition, "pair_id": "one_family", "primary_type": "premise",
              "semantic_group": "one_HELD_family", "condition": condition,
              "split": "internal_heldout_development", "question": "<unsafe> literal " + condition,
              "correct_answer": gold, "lure_answer": "99"}
             for condition, gold in (("trap", "10"), ("clean", "10"), ("counterfactual", "3"))]
    asset = {"alpha": 1.25, "phases": ["decode_only"], "cases": cases, "chunk_index": 1,
             "recipient_scope": "whole_family_HELD_development",
             "recipient_outcomes_used_for_selection": False,
             "bank_authority": {"source_original_transfer_flag": False,
                                "CF_HELD_math_used_for_selection": False}}
    proof = {"status": exporter.STATUS, "job": exporter.JOB, "layer": 55,
             "run_name": "fixture", "archive_sha256": "a" * 64,
             "n_planned_conditions": 18, "n_completed_generations": 18,
             "n_aliased_conditions": 0, "n_unavailable_conditions": 0}
    for gate in ("technical_completed", "causal_protocol_gate", "identity_passed",
                 "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
                 "FULL_all_member_hashes_verified"):
        proof[gate] = True
    rows, attempts, trajectories = [], [], {}
    for case in cases:
        cid = case["case_id"]
        for arm in exporter.ARMS:
            answer = "13" if cid == "trap" else case["correct_answer"]
            valid = True
            label = "other" if cid == "trap" else "correct"
            if arm == "decode_only:K24":
                answer, label = (("10", "correct") if cid == "trap" else
                                 ("11", "other") if cid == "clean" else ("", "other"))
                valid = cid != "counterfactual"
            key = cid + ":" + arm
            rows.append({"case_id": cid, "arm": arm, "condition_key": key,
                         "answer": answer + "<|im_end|>" if answer else "",
                         "answer_label": label, "valid_complete_answer": valid,
                         "hit_max_tokens": False, "generation_calls": 1,
                         "nonzero_edit_steps": int(arm not in {"baseline", "identity"}),
                         "generated_token_ids": [16 if cid != "counterfactual" else 18, 99],
                         "first_head_logits": {"correct_first_token_id": 16},
                         "raw_text": answer})
            attempts.append({"case_id": cid, "arm": arm, "status": "completed"})
            trajectories[key] = [{"control_geometry": {"applied": True, "available": True,
                                                        "hypothetical_own_K24_actual_l2": 2.0}}]
    return proof, asset, rows, attempts, trajectories


def item():
    return exporter.presentation_data(*fixture())


def test_all_wrong_opportunities_damage_invalid_and_norm_steps_are_separate():
    result = item()
    assert result["actual_generations"] == result["planned_conditions"] == 18
    assert result["unique_inputs"] == 3 and result["semantic_groups"] == ["one_HELD_family"]
    main = next(r for r in exporter.endpoints([result]) if r["arm"] == "decode_only:K24")
    assert (main["before_correct"], main["after_correct"]) == (2, 1)
    assert main["active_rescues"] == main["complete_wrong_opportunities"] == 1
    assert main["correct_harmed"] == 2 and main["invalid_or_truncated"] == 1
    rd = next(r for r in exporter.endpoints([result]) if r["arm"] == "decode_only:RD_19101")
    assert rd["active_rescues"] == rd["correct_harmed"] == 0
    assert rd["RD_positive_norm_matched_steps"] == 3
    prefix = [r for r in exporter.prefix_endpoints([result]) if r["arm"] == "decode_only:K24"]
    assert sum(r["inputs"] for r in prefix) == 3
    assert sum(r["active_rescues"] for r in prefix) == main["active_rescues"]
    assert sum(r["correct_harmed"] for r in prefix) == main["correct_harmed"]


@pytest.mark.parametrize("mutation", [
    "gate", "layer_float", "count_float", "alias", "unavailable", "generation_bool",
    "duplicate", "missing", "pending", "valid_bool", "step_bool", "mixed_scope",
])
def test_unverified_or_partial_results_are_never_presented_as_complete(mutation):
    proof, asset, rows, attempts, trajectories = fixture()
    if mutation == "gate":
        proof["causal_protocol_gate"] = False
    elif mutation == "layer_float":
        proof["layer"] = 55.0
    elif mutation == "count_float":
        proof["n_completed_generations"] = 18.0
    elif mutation == "alias":
        proof["n_aliased_conditions"] = 1
    elif mutation == "unavailable":
        proof["n_unavailable_conditions"] = 1
    elif mutation == "generation_bool":
        rows[0]["generation_calls"] = True
    elif mutation == "duplicate":
        rows[2] = copy.deepcopy(rows[1])
    elif mutation == "missing":
        rows.pop()
    elif mutation == "pending":
        attempts[-1]["status"] = "not_run"
    elif mutation == "valid_bool":
        rows[2]["valid_complete_answer"] = 1
    elif mutation == "step_bool":
        rows[2]["nonzero_edit_steps"] = True
    else:
        asset["recipient_scope"] = "discovery"
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, asset, rows, attempts, trajectories)


def test_landing_uses_completed_denominator_and_escapes_verbatim_examples():
    data = item()
    data["export_name"] = "immutable.json"
    html, readme = exporter.landing([data])
    assert "완료 1/4묶음" in html and "3/30입력" in html and "실제 18생성" in html
    assert "&lt;unsafe&gt;" in html and "<unsafe>" not in html
    assert "2 → 1 / 3" in html and "새 독립 최종" in readme
    assert "무작위3방향은 각자의 현재" in html
    assert "문자 첫자리로 대체하지 않음" in html
    with pytest.raises(ValueError):
        exporter.landing([data, copy.deepcopy(data)])


def test_output_is_scoped_immutable_and_landing_update_does_not_touch_source(tmp_path):
    data = item()
    before = exporter.encoded(data)
    paths = exporter.save_export([data], root=tmp_path)
    assert len(paths) == 2 and exporter.encoded(data) == before
    exports = list((tmp_path / exporter.OUTPUT).glob("decode_transfer_*.json"))
    assert len(exports) == 1 and json.loads(exports[0].read_bytes()) == data
    exporter.save_export([data], root=tmp_path)
    assert len(list((tmp_path / exporter.OUTPUT).glob("*.json"))) == 1
    with pytest.raises(ValueError):
        exporter.save_export([data], root=tmp_path, output="results/runs/not_presentation")


def test_display_only_drops_trailing_qwen_markers_never_middle_text():
    assert exporter.numeric_display("13<|im_end|><|endoftext|>") == "13"
    assert exporter.numeric_display("1<|im_end|>3") == "1<|im_end|>3"
    assert exporter.numeric_display("") == "빈 출력"


def test_common_actual_token_miss_is_not_relabelled_by_text_or_selected_away():
    proof, asset, rows, attempts, trajectories = fixture()
    for row in rows:
        if row["case_id"] == "trap" and row["arm"] == "decode_only:K24":
            row.update(answer="13", raw_text="13", answer_label="other")
    result = exporter.presentation_data(proof, asset, rows, attempts, trajectories)
    baseline = next(r for r in result["conditions"] if r["case_id"] == "trap"
                    and r["arm"] == "baseline")
    assert baseline["baseline_first_output_token_id"] == baseline["correct_first_token_id"] == 16
    html, readme = exporter.landing([{**result, "export_name": "fixture.json"}])
    assert "첫 토큰을 맞혔는데도 고치지 못한" in html
    assert "trap (정답10, 13→13)" in readme
    assert result["planned_conditions"] == 18


@pytest.mark.parametrize("mutation", ["bool", "float", "missing", "string_tokens"])
def test_first_token_actual_metadata_must_be_typed_and_present(mutation):
    proof, asset, rows, attempts, trajectories = fixture()
    if mutation == "missing":
        rows[0].pop("first_head_logits")
    elif mutation == "string_tokens":
        rows[0]["generated_token_ids"] = ["16"]
    else:
        rows[0]["first_head_logits"]["correct_first_token_id"] = (
            True if mutation == "bool" else 16.0)
    with pytest.raises(ValueError):
        exporter.presentation_data(proof, asset, rows, attempts, trajectories)

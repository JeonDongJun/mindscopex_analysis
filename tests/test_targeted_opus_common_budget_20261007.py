import copy
import json

import pytest

from experiments.jobs import targeted_opus_common_budget_20261007 as science
from scripts import prepare_opus_common_budget_20261007 as builder


def source(truncated=False):
    return {
        "generated_token_ids": [7] * 4096 if truncated else [7, 8, 99],
        "eos_token_ids": [99],
        "hit_max_tokens": truncated,
        "ended_with_eos": not truncated,
        "answer_label": "truncated" if truncated else "correct",
    }


def test_truncated_source_requires_every_one_of_first4096_ids():
    original = source(True)
    comparison = science.prefix_comparison([7] * 4096 + [8, 99], original)
    assert comparison["prefix_bit_exact"] is True
    assert comparison["source_kind"] == "truncated"
    assert comparison["comparison_kind"] == "first4096_ids"
    assert comparison["full_output_bit_exact"] is None
    changed = [7] * 4096 + [99]
    changed[2450] = 8
    comparison = science.prefix_comparison(changed, original)
    assert comparison["prefix_bit_exact"] is False
    assert comparison["first_mismatch_index"] == 2450


def test_early_EOS_is_not_a_matching_truncated_prefix():
    comparison = science.prefix_comparison([7, 7, 99], source(True))
    assert comparison["prefix_bit_exact"] is False
    assert comparison["first_mismatch_index"] == 2


@pytest.mark.parametrize("fresh", [[7, 8, 99, 10], [7, 8], [7, 9, 99], [7, 8, 100]])
def test_completed_source_requires_whole_output_not_just_old_prefix(fresh):
    comparison = science.prefix_comparison(fresh, source())
    assert comparison["comparison_kind"] == "whole_output_ids"
    assert comparison["prefix_bit_exact"] is False
    assert comparison["full_output_bit_exact"] is False


def test_completed_source_exact_full_output_is_control_not_recovery():
    original = source()
    comparison = science.prefix_comparison([7, 8, 99], original)
    row = {
        "prefix_comparison": comparison,
        "answer_label": "correct",
        "hit_max_tokens": False,
        "valid_complete_answer": True,
    }
    assert comparison["full_output_bit_exact"] is True
    assert science.followup_outcome(row) == "unchanged_EOS_complete_control"
    assert science.label_comparison(row, original) == {
        "source_ON4096_label": "correct",
        "fresh_ON8192_label": "correct",
        "label_unchanged": True,
        "output_comparable": True,
    }


def test_changed_output_never_counts_as_recovery_even_if_final_answer_correct():
    comparison = science.prefix_comparison([8] * 4096 + [99], source(True))
    row = {
        "prefix_comparison": comparison,
        "answer_label": "correct",
        "hit_max_tokens": False,
        "valid_complete_answer": True,
    }
    assert science.followup_outcome(row) == "output_mismatch_not_comparable"
    assert science.label_comparison(row, source(True))["output_comparable"] is False


@pytest.mark.parametrize(
    "hit,valid,label,outcome",
    [
        (True, False, "truncated", "still_truncated"),
        (False, False, "invalid", "invalid_protocol_or_format"),
        (False, True, "correct", "recovered_correct"),
        (False, True, "lure", "completed_wrong"),
        (False, True, "other", "completed_wrong"),
    ],
)
def test_matched_truncation_outcomes_are_separate(hit, valid, label, outcome):
    row = {
        "prefix_comparison": science.prefix_comparison([7] * 4096 + [99], source(True)),
        "answer_label": label,
        "hit_max_tokens": hit,
        "valid_complete_answer": valid,
    }
    assert science.followup_outcome(row) == outcome


@pytest.mark.parametrize(
    "mutation", ["partial", "EOScollision", "missing_eos", "wrong_hit", "wrong_ended", "bool_ids"]
)
def test_rejects_inconsistent_original_actual_token_evidence(mutation):
    original = source(True)
    if mutation == "partial":
        original["generated_token_ids"] = [7] * 4095
    elif mutation == "EOScollision":
        original["generated_token_ids"][50] = 99
    elif mutation == "missing_eos":
        original["eos_token_ids"] = []
    elif mutation == "wrong_hit":
        original["hit_max_tokens"] = False
    elif mutation == "wrong_ended":
        original["ended_with_eos"] = True
    else:
        original["generated_token_ids"][50] = True
    with pytest.raises(ValueError):
        science.source_kind(original)


def test_original_EOS_at4096_boundary_is_completed_control():
    original = source()
    original["generated_token_ids"] = [7] * 4095 + [99]
    assert science.source_kind(original) == "EOS_complete"


def common_source_fixture():
    metadata, rows, evidence = [], [], {}
    for case_id in science.CASE_IDS:
        prefix, condition = case_id.rsplit("__", 1)
        primary, family = (
            ("premise", science.FAMILIES[0])
            if "premise_" in prefix
            else ("role", science.FAMILIES[1])
        )
        case = {
            "case_id": case_id,
            "pair_id": prefix,
            "template_id": family,
            "family": family,
            "primary_type": primary,
            "condition": condition,
            "split": "safety_only" if condition == "counterfactual" else "discovery",
            "prompt": "Frozen question. Give one number only.\nAnswer:",
            "semantic_group": family,
            "correct_answer": "10",
            "lure_answer": "5",
        }
        metadata.append(case)
        evidence[case_id] = {"archive_sha256": "b" * 64}
        for mode in (False, True):
            row = {
                **copy.deepcopy(case),
                **source(mode and condition == "trap"),
                "family": primary,
                "enable_thinking": mode,
                "model_id": "Qwen/Qwen3.5-2B",
                "effective_generation_policy": science.frozen.native.policy(mode),
                "generation_calls": 1,
                "generation_reused_noop": False,
                "first_head_input_sha256": "a" * 64,
            }
            rows.append(row)
    return metadata, rows, evidence


def test_selection_contains_same_six_inputs_including_CF_and_completed_controls():
    metadata, rows, evidence = common_source_fixture()
    before = copy.deepcopy((metadata, rows, evidence))
    cases = builder.select_common_cases(metadata, rows, evidence)
    assert [case["case_id"] for case in cases] == list(science.CASE_IDS)
    assert {case["condition"] for case in cases} == {"trap", "clean", "counterfactual"}
    assert all(case["source_ON4096"]["enable_thinking"] is True for case in cases)
    assert (metadata, rows, evidence) == before


def test_selection_does_not_drop_bad_OFF_answers_or_reselect_after_fresh_results():
    metadata, rows, evidence = common_source_fixture()
    for row in rows:
        if not row["enable_thinking"]:
            row["answer_label"] = "other"
    assert len(builder.select_common_cases(metadata, rows, evidence)) == 6


def test_rejects_duplicate_original_case_mode_matrix():
    metadata, rows, evidence = common_source_fixture()
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="Unique_whole_source_inventory_required"):
        builder.select_common_cases(metadata, rows, evidence)


def test_asset_accepts_all_conditions_not_only_truncated_traps():
    metadata, rows, evidence = common_source_fixture()
    asset = {
        "cases": builder.select_common_cases(metadata, rows, evidence),
        "evaluation_role": science.ROLE,
        "source_dataset_sha256": builder.recovery.DATASET_SHA256,
        "source_budget": 4096,
        "followup_budget": 8192,
        "source_model_revision": "c" * 40,
        "model_manifest": {"id": "Qwen/Qwen3.5-2B", "revision": "c" * 40},
        "source_loading_protocol": "targeted_common_immutable_snapshot",
        "source_results_modified": False,
        "combine_with_original45_accuracy_allowed": False,
        "new_OFF_generations": 0,
    }
    assert len(science.validate_asset(asset)) == 6
    asset["cases"].pop()
    with pytest.raises(ValueError, match="Exact_fixed_common_six"):
        science.validate_asset(asset)


def test_private_function_adaptation_leaves_original_globals_unchanged():
    original = science.frozen.policy()
    adapted = science.isolated_function(science.frozen.policy, {"FOLLOWUP_BUDGET": 9000})
    assert adapted()["max_new_tokens"] == 9000
    assert science.frozen.policy() == original
    assert science.policy()["max_new_tokens"] == 8192
    assert science.policy()["separate_condition"] == "ON8192_fixed_common_six_inputs"


def actual_numeric_row_fixture():
    metadata, rows, evidence = common_source_fixture()
    case = next(
        c
        for c in builder.select_common_cases(metadata, rows, evidence)
        if c["condition"] == "clean"
    )
    state = builder.torch.ones(3, dtype=builder.torch.bfloat16)
    source_on = case["source_ON4096"]
    source_on.update(
        prompt_token_ids=[12, 13],
        chat_template_messages=[{"role": "user", "content": case["prompt"]}],
        multimodal_text_content=False,
        first_head_input_sha256=science.frozen.tensor_digest(state),
        first_head_logits={"capture_count": 1, "head_logits_dtype": "torch.bfloat16"},
    )
    case["source_OFF64"]["answer"] = "10"
    decoded = "trace </think>10"
    raw = "<think>\n" + decoded
    reason, answer = science.frozen.split_qwen_thinking(raw)
    response = science.frozen.QwenTextResponse(
        model_id="Qwen/Qwen3.5-2B",
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=True,
        prompt=case["prompt"],
        correct_answer="10",
        lure_answer="5",
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label="correct",
        input_tokens=2,
        output_tokens=3,
        elapsed_seconds=1.0,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=1,
    )
    row = {
        **json.loads(json.dumps(science.frozen.numeric_behavior_row(response))),
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "primary_type": case["primary_type"],
        "semantic_group": case["semantic_group"],
        "split": case["split"],
        "condition": case["condition"],
        "semantic_family": case["family"],
        "evaluation_role": science.ROLE,
        "source_condition": "ON4096_EOS_complete",
        "followup_condition": "ON8192",
        "source_output_tokens": 3,
        "source_archive_sha256": "b" * 64,
        "source_OFF_label": case["source_OFF64"]["answer_label"],
        "source_OFF_answer": "10",
        "source_OFF_reused_not_regenerated": True,
        "legacy_textual_thinking_fallback_used": False,
        "first_head_logits": source_on["first_head_logits"],
        "first_head_input_sha256": science.frozen.tensor_digest(state),
        "first_head_input_capture_count": 1,
        "prompt_token_ids": [12, 13],
        "generated_token_ids": [7, 8, 99],
        "eos_token_ids": [99],
        "chat_template_messages": source_on["chat_template_messages"],
        "multimodal_text_content": False,
        "ended_with_eos": True,
        "thinking_open_tag_synthesized_from_prompt": True,
        "generation_calls": 1,
        "max_retries": 0,
        "generation_reused_noop": False,
        "use_cache": True,
        "effective_generation_policy": science.policy(),
        "decoded_generated_text": decoded,
        "prefix_comparison": science.prefix_comparison([7, 8, 99], source_on),
    }
    row["followup_outcome"] = science.followup_outcome(row)
    row["label_comparison"] = science.label_comparison(row, source_on)
    return row, case, state


def test_cpu_numeric_and_native_head_recount_accepts_only_exact_evidence():
    row, case, state = actual_numeric_row_fixture()
    before = copy.deepcopy((row, case))
    builder.audit_row(
        row, case, state, {case["case_id"]: [12, 13]}, "Qwen/Qwen3.5-2B", {"hidden_size": 3}
    )
    assert (row, case) == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("generation_calls", True),
        ("generation_calls", 2),
        ("max_retries", 1),
        ("use_cache", False),
        ("first_head_input_capture_count", True),
        ("model_id", "Qwen/Qwen3.5-9B"),
        ("prompt_token_ids", [12, 14]),
        ("condition", "trap"),
        ("source_condition", "ON4096_truncated"),
        ("answer", "5"),
        ("first_head_input_sha256", "0" * 64),
        ("first_head_logits", {"capture_count": 2}),
        ("label_comparison", {"output_comparable": False}),
        ("prefix_comparison", {"prefix_bit_exact": False}),
    ],
)
def test_cpu_audit_rejects_tampered_actual_tokens_scoring_and_prefill(field, value):
    row, case, state = actual_numeric_row_fixture()
    row[field] = value
    with pytest.raises(ValueError):
        builder.audit_row(
            row, case, state, {case["case_id"]: [12, 13]}, "Qwen/Qwen3.5-2B", {"hidden_size": 3}
        )


def test_cpu_audit_rejects_changed_actual_BF16_head_state():
    row, case, state = actual_numeric_row_fixture()
    state[0] = 2
    with pytest.raises(ValueError, match="Actual_native_head"):
        builder.audit_row(
            row, case, state, {case["case_id"]: [12, 13]}, "Qwen/Qwen3.5-2B", {"hidden_size": 3}
        )

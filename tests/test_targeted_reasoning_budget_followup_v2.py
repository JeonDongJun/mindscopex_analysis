"""Exact family boundary, immutable old numeric code and real CPU ON8192 calls."""

import copy

import pytest
from test_targeted_reasoning_budget_followup import Processor, Toy, source_fixture

from experiments.jobs import targeted_reasoning_budget_followup_v2 as science
from scripts import prepare_targeted_reasoning_budget_followup_v2_20261007 as builder


def recovered_fixture(count=1):
    """Upstream science proof is explicitly a fixture; generation below is real CPU."""
    source = source_fixture(count)
    for case in source["cases"]:
        case["family"] = "semantic_template_not_primary_type"
    source["source_evidence"].update(
        source_job="targeted_multimodel_behavior",
        source_dataset_sha256=builder.recovery.ASSET_SHA,
        family_collision_recovery={"id": builder.recovery.RECOVERY_ID},
        original_workflow={
            "status": "failed",
            "error": "analysis returned 1",
            "original_state_modified": False,
            "controller_success_inferred": False,
        },
    )
    model = Toy().eval()
    for row in source["rows"]:
        row["family"] = row["primary_type"]
        if row["enable_thinking"] is True:
            case = next(c for c in source["cases"] if c["case_id"] == row["case_id"])
            selected = {
                **case,
                "source_trap_ON4096": row,
                "source_trap_OFF64": next(
                    r
                    for r in source["rows"]
                    if r["case_id"] == row["case_id"] and not r["enable_thinking"]
                ),
                "source_evidence": source["source_evidence"],
            }
            actual, head = science.frozen.generate_case(
                model, Processor(), selected, source["model_manifest"]["id"]
            )
            row["first_head_logits"] = actual["first_head_logits"]
            row["first_head_input_sha256"] = builder.tensor_digest(head)
    return source


@pytest.mark.parametrize("outcome", ["correct", "wrong", "truncated", "prefix_mismatch"])
def test_actual_one_native_call_family_semantics_and_complete_source_prefix(outcome):
    source = recovered_fixture()
    case = builder.qualified_cases(source)[0]
    before = copy.deepcopy(case)
    model = Toy(outcome).eval()
    row, head = science.generate_case(model, Processor(), case, source["model_manifest"]["id"])
    assert model.calls == 1 and row["generation_calls"] == 1
    assert row["family"] == "relation"
    assert row["semantic_family"] == "semantic_template_not_primary_type"
    assert row["source_original_workflow_status"] == "failed"
    assert row["first_head_logits"] == case["source_trap_ON4096"]["first_head_logits"]
    assert builder.tensor_digest(head) == case["source_trap_ON4096"]["first_head_input_sha256"]
    assert row["prefix_comparison"]["prefix_bit_exact"] is (outcome != "prefix_mismatch")
    assert case == before


def test_changed_original_head_logit_fails_not_recovery():
    case = builder.qualified_cases(recovered_fixture())[0]
    case["source_trap_ON4096"]["first_head_logits"]["global_max_logit"] += 1
    with pytest.raises(ValueError, match="first_head_logits"):
        science.generate_case(Toy().eval(), Processor(), case, "Qwen/Qwen3.5-2B")


def test_isolated_code_has_same_body_without_mutating_old_globals():
    before = dict(science.frozen.run.__globals__)
    isolated = science.isolated_function(science.frozen.run, {"ROOT": "new_not_original"})
    assert isolated.__code__ is science.frozen.run.__code__
    assert isolated.__globals__["ROOT"] == "new_not_original"
    assert science.frozen.run.__globals__ == before


def test_wrong_family_source_not_projected_into_valid_scoring():
    source = recovered_fixture()
    files, _, _ = builder.build_inputs(["source_fixture"], source_reader=lambda *a, **k: source)
    asset = next(
        __import__("json").loads(raw) for path, raw in files.items() if path.endswith(".json")
    )
    assert science.validate_asset(asset)
    asset["cases"][0]["source_trap_OFF64"]["family"] = "semantic_template_not_primary_type"
    with pytest.raises(ValueError, match="scorer_family"):
        science.validate_asset(asset)


def test_new_summary_is_separate_not_original_overall_accuracy():
    value = science.summary([], [], False)
    assert value["job"] == science.JOB
    assert value["combine_with_full96_accuracy_allowed"] is False
    assert value["source_results_modified"] is False
    assert value["family_projection_protocol"] == science.FAMILY_PROTOCOL

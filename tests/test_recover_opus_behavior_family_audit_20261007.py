import copy

import pytest

from scripts.recover_opus_behavior_family_audit_20261007 import (
    APPROVED_JOBS,
    make_projection_audit_row,
    project_case_family,
    typed_equal,
    validate_projection_witnesses,
)


def example():
    case = {
        "case_id": "new_family__trap",
        "family": "new_family",
        "template_id": "new_family",
        "primary_type": "premise",
        "prompt": "A frozen problem. Give one number only.\nAnswer:",
        "correct_answer": "7",
        "lure_answer": "4",
        "split": "discovery",
        "condition": "trap",
        "extra": {"flag": True, "names": ["a", "b"]},
    }
    row = copy.deepcopy(case)
    row.update(family="premise", enable_thinking=False, generated_token_ids=[7, 8])
    return row, case


def test_projects_only_family_without_mutating_originals():
    row, case = example()
    before_row, before_case = copy.deepcopy(row), copy.deepcopy(case)
    projected = project_case_family(row, case)
    assert projected == {**case, "family": "premise"}
    assert row == before_row and case == before_case
    projected["extra"]["names"].append("changed temporary copy")
    assert row == before_row and case == before_case


def test_private_hook_calls_native_audit_and_retains_witness():
    row, case = example()
    before_row, before_case = copy.deepcopy(row), copy.deepcopy(case)
    config, captured, prompt_map = object(), object(), object()
    called = []

    def native_audit(actual_row, projected, own_config, own_capture, own_map):
        assert actual_row == before_row
        assert projected == {**before_case, "family": "premise"}
        assert (own_config, own_capture, own_map) == (config, captured, prompt_map)
        actual_row["extra"]["names"].append("detached row")
        projected["extra"]["names"].append("detached case")
        called.append(True)
        return "native audit return"

    witnesses = []
    hook = make_projection_audit_row(native_audit, witnesses)
    assert hook(row, case, config, captured, prompt_map) == "native audit return"
    assert called == [True]
    assert row == before_row and case == before_case
    assert witnesses == [
        {
            "case_id": "new_family__trap",
            "enable_thinking": False,
            "original_dataset_family": "new_family",
            "actual_scoring_family": "premise",
            "projected_field": "family",
            "other_original_fields_exact": True,
        }
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("correct_answer", "99"),
        ("lure_answer", "99"),
        ("split", "heldout"),
        ("prompt", "different question"),
        ("primary_type", "role"),
        ("condition", "clean"),
        ("template_id", "different_family"),
        ("extra", {"flag": 1, "names": ["a", "b"]}),
    ],
)
def test_rejects_any_nonfamily_metadata_difference(field, value):
    row, case = example()
    row[field] = value
    with pytest.raises(ValueError, match="Nonfamily_frozen_case_metadata_mismatch"):
        project_case_family(row, case)


@pytest.mark.parametrize("wrong_family", ["new_family", "role", None, 1, ""])
def test_rejects_actual_family_other_than_exact_primary_type(wrong_family):
    row, case = example()
    row["family"] = wrong_family
    with pytest.raises(ValueError, match="Exact_template_to_primary_family_override"):
        project_case_family(row, case)


def test_rejects_source_family_other_than_template_id():
    row, case = example()
    case["family"] = "wrong_original_family"
    with pytest.raises(ValueError, match="Exact_template_to_primary_family_override"):
        project_case_family(row, case)


def test_missing_nullable_original_field_is_not_allowed():
    row, case = example()
    case["nullable"] = None
    with pytest.raises(ValueError, match="Nonfamily_frozen_case_metadata_mismatch_nullable"):
        project_case_family(row, case)


def test_failed_native_audit_is_not_recorded_as_a_successful_witness():
    row, case = example()

    def native_audit(*args):
        raise ValueError("Native_token_proof_failed")

    witnesses = []
    with pytest.raises(ValueError, match="Native_token_proof_failed"):
        make_projection_audit_row(native_audit, witnesses)(row, case, None, None, None)
    assert witnesses == []


def test_typed_equality_does_not_coerce_metadata():
    assert not typed_equal(True, 1)
    assert not typed_equal({"x": True}, {"x": 1})
    assert not typed_equal([1], [1.0])
    assert not typed_equal({"x": None}, {})
    assert typed_equal({"b": [True, 2], "a": None}, {"a": None, "b": [True, 2]})


def test_exact_four_models_two_chunks_only():
    assert len(APPROVED_JOBS) == 8
    assert {model for model, _ in APPROVED_JOBS.values()} == {
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.5-35B-A3B",
    }
    assert {chunk for _, chunk in APPROVED_JOBS.values()} == {1, 2}


def test_saved_witness_recheck_requires_exact_original_family_and_rows():
    row, case = example()
    second = {**copy.deepcopy(row), "enable_thinking": True}
    witnesses = []
    hook = make_projection_audit_row(lambda *args: None, witnesses)
    for own_row in (row, second):
        hook(own_row, case, None, None, None)
    receipt = {
        "projection": {
            "scope": "temporary_audit_case_argument_only",
            "only_projected_field": "family",
            "other_original_metadata_exact": True,
            "row_count": 2,
            "witnesses": witnesses,
        }
    }
    validate_projection_witnesses(receipt, [row, second], [case])
    receipt["projection"]["witnesses"][0]["original_dataset_family"] = "wrong"
    with pytest.raises(ValueError, match="Saved_projection_witnesses_mismatch"):
        validate_projection_witnesses(receipt, [row, second], [case])

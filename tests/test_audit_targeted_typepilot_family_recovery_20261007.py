"""Strict family-only recovery tests; actual FULL and narrow row metadata gates."""

import copy
import json
import tomllib
from pathlib import Path

import pytest
import torch

from scripts import audit_targeted_typepilot_family_recovery_20261007 as recovery

RUN = recovery.ROOT / "results/runs/20261007-020108_targeted_20261007_typepilot96v2_2b_c01"


def actual():
    if not RUN.is_dir():
        pytest.skip("Actual typepilot FULL unavailable in checkout")
    config = tomllib.loads((RUN / "config.toml").read_text())
    cases = recovery.exact_cases(config)
    rows = json.loads((RUN / "artifacts/baselines.json").read_bytes())
    row = rows[0]
    states = torch.load(RUN / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    key = row["case_id"] + ("::ON" if row["enable_thinking"] else "::OFF")
    prompts = json.loads((RUN / "artifacts/prompt_token_ids.json").read_bytes())
    return config, cases[row["case_id"]], row, states[key], prompts


def test_original_audit_body_AST_exact_and_actual_64row_FULL_recovery():
    assert recovery.verify_AST_identity() is True
    audit = recovery.audit_run(RUN)
    assert audit["status"] == "verified_complete_multimodel_behavior"
    assert audit["dataset_sha256"] == recovery.ASSET_SHA
    assert (
        audit["archive_sha256"]
        == "fc359bb44a3088a2056330c3d55e98f5854170bc5330ffd8f908b33baac1d30f"
    )
    proof = audit["family_collision_recovery"]
    assert proof["rows_checked"] == 64
    assert len(proof["FULL_all_member_sha256"]) > len(audit["file_sha256"])
    assert proof["GPU_calls"] == proof["queue_writes"] == proof["state_writes"] == 0
    assert proof["original_workflow_status"] == "not_inferred_by_scientific_auditor"
    assert all(
        row["metadata_difference_fields"] == ["family"]
        and row["row_scorer_family"] == row["primary_type"]
        for row in proof["metadata_collision_rows"]
    )


def test_original_failure_preserved_and_corrected_view_does_not_mutate_rows_cases():
    config, case, row, states, prompts = actual()
    original = copy.deepcopy((case, row))
    with pytest.raises(ValueError, match="Frozen_case_metadata_mismatch"):
        recovery.original.audit_row(row, case, config, states, prompts)
    recovery.audit_row(row, case, config, states, prompts)
    assert (case, row) == original
    assert case["family"] != row["family"]
    assert row["family"] == case["primary_type"]


@pytest.mark.parametrize(
    "field",
    [
        "question",
        "prompt",
        "correct_answer",
        "lure_answer",
        "family",
        "primary_type",
        "pair_id",
        "split",
        "facts",
    ],
)
def test_source_case_must_be_exact_original_semantic_metadata(field):
    config, case, row, states, prompts = actual()
    case = copy.deepcopy(case)
    case[field] = "tampered"
    with pytest.raises(ValueError, match="Authoritative_exact_source_case"):
        recovery.audit_row(row, case, config, states, prompts)


@pytest.mark.parametrize("family", [None, 0, False, "weighted_group_mean", "premise"])
def test_scorer_family_must_be_strict_primary_type_not_any_semantic_relabel(family):
    config, case, row, states, prompts = actual()
    row = {**row, "family": family}
    with pytest.raises(ValueError, match="scorer_family_must_equal_primary_type"):
        recovery.audit_row(row, case, config, states, prompts)


@pytest.mark.parametrize("field", ["correct_answer", "prompt", "question", "condition"])
def test_unrelated_row_metadata_mismatch_remains_rejected(field):
    config, case, row, states, prompts = actual()
    row = {**row, field: "tampered"}
    with pytest.raises(ValueError, match="Frozen_case_metadata_mismatch"):
        recovery.audit_row(row, case, config, states, prompts)


@pytest.mark.parametrize(
    "field",
    [
        "answer",
        "answer_label",
        "seed",
        "generated_token_ids",
        "first_head_input_sha256",
        "thinking_protocol_ok",
    ],
)
def test_all_later_native_scoring_seed_and_head_gates_remain_active(field):
    config, case, row, states, prompts = actual()
    row = {**row, field: "tampered"}
    with pytest.raises((ValueError, TypeError)):
        recovery.audit_row(row, case, config, states, prompts)


@pytest.mark.parametrize("field", ["cohort_sha256", "job_source_sha256", "builder_source_sha256"])
def test_only_exact_frozen_dataset_and_two_source_SHA_are_admitted(field):
    config, case, row, states, prompts = actual()
    config = copy.deepcopy(config)
    config["provenance"][field] = "0" * 64
    with pytest.raises(ValueError, match="Only_exact_typepilot"):
        recovery.audit_row(row, case, config, states, prompts)


def test_no_family_exception_for_foreign_structural_dataset_or_V2_job():
    config, case, row, states, prompts = actual()
    config = copy.deepcopy(config)
    config["run"]["job"] = "targeted_multimodel_behavior_v2"
    with pytest.raises(ValueError, match="Only_exact_typepilot"):
        recovery.audit_row(row, case, config, states, prompts)


def test_actual_head_tensor_and_partial_execution_tamper_cannot_be_recovered(monkeypatch):
    original = Path.read_bytes
    tensor = RUN / "artifacts/prefill_states.pt"
    monkeypatch.setattr(Path, "read_bytes", lambda p: b"changed" if p == tensor else original(p))
    with pytest.raises(ValueError):
        recovery.audit_run(RUN)

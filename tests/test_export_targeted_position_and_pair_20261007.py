"""Presentation reads actual native CPU FULL fixtures; no new model generation."""

import copy
import json
import shutil

import pytest
import test_targeted_cat_pair_sufficiency as pair_fixtures
import test_targeted_route_decode_position_causal as position_fixtures
import torch

from scripts import export_targeted_position_and_pair_20261007 as exporter

pair_full_run = pair_fixtures.full_run
position_full_run = position_fixtures.full_run
temporary = position_fixtures.temporary


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_position_actual_fresh_FULL_numbers_are_conditions_not30questions(
    position_full_run, temporary
):
    shutil.copyfile(exporter.ROOT / exporter.SCRIPT_PATH, temporary / exporter.SCRIPT_PATH)
    data = exporter.read_actual("position", position_full_run, root=temporary)
    assert data["FULL_verified"] is True
    assert data["counts"]["unique_inputs"] == 3
    assert data["counts"]["planned_condition_slots"] == 30
    assert data["counts"]["actual_current_generations"] == 30
    assert data["source_reference_new_generations"] == 0
    assert data["later_edits_cannot_retract_already_emitted_numeric_prefix"] is True
    first = [r for r in data["conditions"] if r.get("phase") == "first_decode_only"]
    later = [r for r in data["conditions"] if r.get("phase") == "later_decode_only"]
    assert all(r["edited_step_ordinals"] == [1] for r in first)
    assert all(r["edited_step_ordinals"] == [2] for r in later)
    assert all(r["first_generated_token_value_used_to_trigger"] is False for r in first + later)
    assert data["source_attestation"]["actual_fresh_own_FULL_auditor_called"] is True
    paths = exporter.save(data, root=temporary)
    assert len(paths) == 3 and all("route_decode_position" in p for p in paths)


def test_pair_current_alias_HEAD_source_proof_not_FP32_or_globalminimum(pair_full_run):
    root, run, _ = pair_full_run
    shutil.copyfile(exporter.ROOT / exporter.SCRIPT_PATH, root / exporter.SCRIPT_PATH)
    data = exporter.read_actual("pair", run, root=root)
    assert data["counts"]["unique_inputs"] == 1
    assert data["counts"]["planned_condition_slots"] == 18
    assert data["counts"]["actual_current_generations"] < 18
    assert data["counts"]["current_exact_aliases"] > 0
    assert data["context_pair_sufficiency_not_global_minimum"] is True
    assert data["old_FP32_single_feature_efficacy_reused"] is False
    assert data["independent_final_validation"] is False
    aliases = [r for r in data["conditions"] if r["generation_origin"] == "current_exact_alias"]
    assert all(r["actual_generation_calls"] == 0 for r in aliases)
    assert all(r["native_first_head"] is not None for r in aliases)
    assert data["counts"]["archived_generation_aliases"] == 0
    paths = exporter.save(data, root=root)
    assert len(paths) == 3 and all("cat_pair" in p for p in paths)


@pytest.mark.parametrize(
    "gate",
    ["causal_protocol_gate", "technical_completed", "FULL_all_member_hashes_verified", "status"],
)
def test_wrong_kind_or_failed_own_proof_cannot_be_presented(position_full_run, temporary, gate):
    proof = exporter.route.audit_run(position_full_run, root=temporary, checkpoint="CPU_fake")
    values, _, _ = exporter.route.frozen.verify_full_bundle(
        position_full_run, exporter.route.REQUIRED
    )
    asset = json.loads((position_full_run / "artifacts/original_cohort.json").read_bytes())
    proof[gate] = "wrong" if gate == "status" else False
    with pytest.raises(ValueError):
        exporter.presentation_data(
            "position",
            proof,
            asset,
            values["response_ledger.json"],
            values["attempt_ledger.json"],
            values["trajectory_ledger.json"],
        )


def test_wrong_ROLE_or_missing_case_cannot_be_silently_pooled(pair_full_run):
    root, run, _ = pair_full_run
    proof = exporter.cat.audit_run(run, root=root)
    values, _, _ = exporter.cat.frozen.verify_full_bundle(run, exporter.cat.REQUIRED)
    asset = copy.deepcopy(values["original_cohort.json"])
    rows = copy.deepcopy(values["response_ledger.json"])
    rows[0]["evaluation_role"] = "other_model_or_protocol"
    with pytest.raises(ValueError):
        exporter.presentation_data("pair", proof, asset, rows, values["attempt_ledger.json"])

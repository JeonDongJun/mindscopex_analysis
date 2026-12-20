"""Actual CPU native hooks and alpha1 paired state geometry; no model downloads."""

import copy

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor, case

from experiments.jobs import targeted_whole_clean_residual_patch as science


@pytest.mark.parametrize("layer", [47, 55, 63])
def test_actual_native_alpha1_donor_copy_identity_and_cleanup(layer):
    model, processor = Model(), Processor()
    initial = science.base.hook_inventory(model)
    baseline, before = science.generate_native(
        model, processor, case(), layer=layer, arm="baseline"
    )
    identity, same = science.generate_native(
        model, processor, case(), layer=layer, arm="identity", replacement=before["h0"]
    )
    science.verify_identity(identity, same, baseline, before["head_input"])
    donor = torch.full((5120,), -4.0, dtype=torch.bfloat16)
    patched, actual = science.generate_native(
        model, processor, case(), layer=layer, arm="opposite_pair_state", replacement=donor
    )
    assert torch.equal(actual["actual"], donor)
    assert torch.equal(actual["h0"], before["h0"])
    assert patched["raw_text"] != baseline["raw_text"]
    assert patched["evaluation_role"] == science.ROLE
    assert model.actual_generation_calls == 3
    assert science.base.hook_inventory(model) == initial


def test_primary_copy_is_exact_BF16_and_random_norms_are_physical():
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    donor = h0.clone()
    donor[:100] = -1.0
    posts, receipts = science.make_posts(
        h0, donor, science.base.frozen_random_directions(), donor_case_id="clean"
    )
    assert torch.equal(posts["opposite_pair_state"], donor)
    assert receipts["opposite_pair_state"]["alpha"] == 1.0
    assert receipts["opposite_pair_state"]["actual_l2"] == 20.0
    assert receipts["opposite_pair_state"]["exact_donor_BF16_copy"] is True
    for seed in science.SEEDS:
        receipt = receipts[f"RD_{seed}"]
        assert receipt["outcomes_read"] is False
        assert receipt["target_l2"] == 20.0
        assert receipt["actual_l2"] == science.base.physical_norm(
            posts[f"RD_{seed}"].float() - h0.float()
        )
        if receipt["available"]:
            assert receipt["relative_gap"] <= 0.01


def test_direct_copy_does_not_rely_on_cancellation_subtraction():
    h0 = torch.full((5120,), 1e20, dtype=torch.bfloat16)
    donor = torch.ones(5120, dtype=torch.bfloat16)
    # FP32 recipient + (donor - recipient) would erase the small donor value.
    assert not torch.equal((h0.float() + donor.float() - h0.float()).bfloat16(), donor)
    directions = science.base.frozen_random_directions()
    # Keep this exact-copy test focused; avoid a huge-norm search.
    from unittest.mock import patch

    with patch.object(
        science.base,
        "match_norm",
        return_value=(h0.clone(), {"available": False, "actual_l2": 0.0}),
    ):
        posts, _ = science.make_posts(h0, donor, directions, donor_case_id="clean")
    assert torch.equal(posts["opposite_pair_state"], donor)


@pytest.mark.parametrize("bad_layer", [True, 47.0, 0, 64])
def test_invalid_layer_fails_before_actual_generation(bad_layer):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), case(), layer=bad_layer, arm="baseline")
    assert model.actual_generation_calls == 0


@pytest.mark.parametrize("arm", ["K24", "alpha0.5", "alpha1.5"])
def test_other_feature_or_dose_arms_are_not_registered(arm):
    model = Model()
    with pytest.raises(ValueError, match="Prespecified"):
        science.generate_native(model, Processor(), case(), layer=55, arm=arm)
    assert model.actual_generation_calls == 0


@pytest.mark.parametrize("gate", ["technical_completed", "causal_protocol_gate"])
def test_no_done_when_protocol_failed(gate, capsys):
    summary = {
        "technical_completed": True,
        "causal_protocol_gate": True,
        "layer_zero_based": 55,
        "n_generated_conditions": 12,
        "n_unavailable_conditions": 0,
    }
    summary[gate] = False
    with pytest.raises(ValueError, match="before_DONE"):
        science.emit_verified_done("path", summary)
    assert capsys.readouterr().out == ""


def test_matrix_not_independent_replicates_and_missing_control_never_zero():
    cases = [{"case_id": "trap", "condition": "trap"}, {"case_id": "clean", "condition": "clean"}]
    attempts = science.planned_attempts(cases)
    assert len(attempts) == 12
    for item in attempts:
        item["status"] = "completed" if item["arm"] == "baseline" else "unavailable"
    rows = [
        {"case_id": "trap", "arm": "baseline", "answer": "10", "answer_label": "other"},
        {"case_id": "clean", "arm": "baseline", "answer": "7", "answer_label": "correct"},
    ]
    summary = science.evaluate(
        rows,
        attempts,
        {"cases": cases, "layer_zero_based": 55},
        completed=True,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    assert summary["n_unique_inputs"] == 2
    assert summary["n_unavailable_conditions"] == 10
    assert all(
        r["after_answer"] is None and r["intervention_correct"] is None for r in summary["strata"]
    )
    assert summary["SAE_loaded"] is False


def test_identity_requires_actual_head_not_just_same_text():
    model, processor = Model(), Processor()
    row, captured = science.generate_native(model, processor, case(), layer=55, arm="baseline")
    same = copy.deepcopy(row)
    changed = captured["head_input"].clone()
    changed[0] += 1
    with pytest.raises(ValueError, match="identity"):
        science.verify_identity(same, {"head_input": changed}, row, captured["head_input"])

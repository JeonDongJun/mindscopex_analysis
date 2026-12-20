"""CPU-only sealed alpha/own-row physical transfer regressions."""

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_fixed_bank_transfer as science


def cases():
    return [
        {
            "case_id": "held_" + condition,
            "pair_id": "unseen_family_pair",
            "primary_type": "role",
            "family": "original_held_semantic_template",
            "semantic_group": "whole_family_holdout",
            "condition": condition,
            "split": "internal_heldout_development",
            "prompt": "CPU only\nAnswer:",
            "correct_answer": "0",
            "lure_answer": "1",
            "evaluation_role": "original_source_role",
            "transfer_scope": "typepilot_whole_family_held_development",
        }
        for condition in ("trap", "clean", "counterfactual")
    ]


@pytest.mark.parametrize("bad", [True, 55.0, 47, 63, None])
def test_L55_only_layer_guard_before_actual_generation(bad):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), cases()[0], layer=bad, arm="baseline")
    assert model.actual_generation_calls == 0


@pytest.mark.parametrize("bad", [True, 1, 0.0, -1.0, float("nan"), float("inf"), None])
def test_sealed_positive_float_alpha_only(bad):
    with pytest.raises(ValueError):
        science.checked_alpha(bad)


def test_actual_native_identity_keeps_source_role_and_tokens(capsys):
    model, processor, case = Model(), Processor(), cases()[0]
    row, captured = science.generate_native(model, processor, case, layer=55, arm="baseline")
    repeat, same = science.generate_native(
        model, processor, case, layer=55, arm="identity", replacement=captured["h0"]
    )
    assert row["evaluation_role"] == science.ROLE
    assert case["evaluation_role"] == "original_source_role"
    assert row["generated_token_ids"] == repeat["generated_token_ids"]
    assert torch.equal(captured["head_input"], same["head_input"])
    assert model.actual_generation_calls == 2
    assert len(science.planned_attempts(cases())) == 18


def test_only_positive_own_coefficients_removed_error_and_negative_preserved():
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    positive, negative = torch.zeros(5120), torch.zeros(5120)
    positive[0], negative[1] = 0.125, 2.0
    enc = {"indices": [0, 1], "values": [2.0, -3.0]}
    bank = {"feature_ids": [0, 1], "bank_id": "sealed"}
    posts, receipt = science.make_posts(
        h0, enc, bank, {0: positive, 1: negative}, science.base.frozen_random_directions(), 1.25
    )
    assert receipt["fixed_bank"]["active_features"] == [
        {"feature_id": 0, "activation": 2.0, "removed": 2.0}
    ]
    assert posts["fixed_bank"][1:].equal(h0[1:])
    assert receipt["fixed_bank"]["outcomes_read"] is False
    assert receipt["fixed_bank"]["sealed_before_transfer"] is True
    assert receipt["fixed_bank"]["alpha"] == 1.25


def test_zero_positive_activation_is_exact_noop_not_transfer_improvement():
    h0 = torch.ones(5120, dtype=torch.bfloat16)
    posts, receipts = science.make_posts(
        h0,
        {"indices": [0], "values": [-5.0]},
        {"feature_ids": [0], "bank_id": "sealed"},
        {0: torch.ones(5120)},
        science.base.frozen_random_directions(),
        0.5,
    )
    assert all(post is not None and torch.equal(post, h0) for post in posts.values())
    assert receipts["fixed_bank"]["actual_l2"] == 0.0
    rows = [
        {
            "case_id": c["case_id"],
            "arm": a,
            "answer_label": "correct",
            "actual_edit_l2": 0.0,
            "generation_calls": int(a in {"baseline", "identity"}),
        }
        for c in cases()
        for a in science.ARMS
    ]
    attempts = science.planned_attempts(cases())
    for a in attempts:
        a["status"] = "completed" if a["arm"] in {"baseline", "identity"} else "aliased"
    summary = science.evaluate(
        rows,
        attempts,
        {"cases": cases(), "alpha": 0.5, "bank_primary_type": "role"},
        completed=True,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    assert summary["causal_protocol_gate"] is True
    assert all(
        r["foil_to_correct_active"] == r["OTHER_to_correct_active"] == 0 for r in summary["strata"]
    )
    assert all(r["active_cases"] == 0 for r in summary["strata"])
    assert summary["n_aliased_conditions"] == 12


@pytest.mark.parametrize("gate", ["technical_completed", "causal_protocol_gate"])
def test_done_only_after_actual_technical_restoration(gate, capsys):
    summary = {
        "technical_completed": True,
        "causal_protocol_gate": True,
        "n_generated_conditions": 6,
        "n_planned_conditions": 18,
    }
    summary[gate] = False
    with pytest.raises(ValueError):
        science.emit_verified_done("none", summary)
    assert capsys.readouterr().out == ""


def test_verified_completion_prints_actual_DONE(capsys):
    science.emit_verified_done(
        "none",
        {
            "technical_completed": True,
            "causal_protocol_gate": True,
            "n_generated_conditions": 10,
            "n_planned_conditions": 18,
        },
    )
    assert capsys.readouterr().out.startswith("DONE fixed-bank native transfer L55:")

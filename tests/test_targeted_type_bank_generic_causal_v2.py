"""CPU-only dynamic pair, own-layer observer and physical-alias regressions."""

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_type_bank_generic_causal_v2 as science


def cases():
    return [
        {
            "case_id": "newpair_" + condition,
            "pair_id": "not_transport02",
            "condition": condition,
            "split": "safety_only" if condition == "counterfactual" else "discovery",
            "prompt": "CPU only\nAnswer:",
            "correct_answer": "1",
            "lure_answer": "0",
            "primary_type": "role",
            "family": "original_semantic_template",
            "semantic_group": "new_group",
            "evaluation_role": "original_source_role",
        }
        for condition in ("trap", "clean", "counterfactual")
    ]


def banks():
    return [
        {"feature_ids": [0], "requested_widths": [8], "bank_id": "small"},
        {"feature_ids": [0, 1], "requested_widths": [24], "bank_id": "large"},
    ]


def test_dynamic_three_inputs_seven_slots_and_short_alias_width():
    assert len(science.base.planned_attempts(cases(), banks())) == 21
    short = [{"feature_ids": [0], "requested_widths": [8, 24], "bank_id": "same"}]
    assert len(science.base.planned_attempts(cases(), short)) == 18


@pytest.mark.parametrize("layer", [47, 55, 63])
def test_actual_native_layer_role_head_identity_and_cleanup(layer):
    model, processor = Model(), Processor()
    case = cases()[0]
    before = science.base.hook_inventory(model)
    row, captured = science.generate_native(model, processor, case, layer=layer, arm="baseline")
    identity, same = science.generate_native(
        model, processor, case, layer=layer, arm="identity", replacement=captured["h0"]
    )
    assert row["evaluation_role"] == identity["evaluation_role"] == science.ROLE
    assert case["evaluation_role"] == "original_source_role"
    assert case["family"] == "original_semantic_template"
    assert row["family"] == "role"
    assert row["generated_token_ids"] == identity["generated_token_ids"]
    assert torch.equal(captured["head_input"], same["head_input"])
    assert row["layer_zero_based"] == layer
    assert science.base.hook_inventory(model) == before


@pytest.mark.parametrize("layer", [True, 55.0, "47", None, 48])
def test_invalid_own_layer_fails_before_generation(layer):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), cases()[0], layer=layer, arm="baseline")
    assert model.actual_generation_calls == 0


def test_no_positive_activation_keeps_exact_physical_state_and_error():
    h0 = torch.full((5120,), 2.0, dtype=torch.bfloat16)
    unit, active = science.base.canonical_unit(h0, {0: -3.0}, {0: torch.ones(5120)}, [0])
    assert torch.equal(unit, h0) and active == []


@pytest.mark.parametrize("gate", ["technical_completed", "causal_protocol_gate"])
def test_done_requires_all_technical_gates(gate, capsys):
    summary = {
        "technical_completed": True,
        "causal_protocol_gate": True,
        "layer_zero_based": 47,
        "n_generated_conditions": 10,
        "n_planned_conditions": 21,
        "n_unavailable_conditions": 0,
    }
    summary[gate] = False
    with pytest.raises(ValueError):
        science.emit_verified_done("none", summary)
    assert capsys.readouterr().out == ""


def test_complete_emits_real_transport_marker(capsys):
    summary = {
        "technical_completed": True,
        "causal_protocol_gate": True,
        "layer_zero_based": 63,
        "n_generated_conditions": 10,
        "n_planned_conditions": 21,
        "n_unavailable_conditions": 0,
    }
    science.emit_verified_done("none", summary)
    assert capsys.readouterr().out.startswith("DONE generic own-layer native causal L63:")

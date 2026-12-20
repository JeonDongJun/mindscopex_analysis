"""Actual CPU native all-site capture, prospective edits, and no-op alias policy."""

import copy

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor, case

from experiments.jobs import targeted_earlier_residual_layer_grid as science


@pytest.mark.parametrize("layer", science.LAYERS)
def test_actual_shared_capture_identity_donor_and_hook_cleanup(layer):
    model, processor = Model(), Processor()
    before = science.base.hook_inventory(model)
    baseline, captured = science.generate_baseline(model, processor, case())
    assert set(captured["states"]) == set(science.CAPTURE)
    assert baseline["shared_prefill_calls"] == {str(k): 1 for k in science.CAPTURE}
    identity, same = science.generate_site(
        model, processor, case(), layer=layer, arm="identity", replacement=captured["states"][layer]
    )
    science.frozen.verify_identity(
        identity,
        same,
        science.baseline_view(baseline, captured["states"], layer),
        captured["head_input"],
    )
    donor = torch.full((5120,), -4.0, dtype=torch.bfloat16)
    row, edited = science.generate_site(
        model, processor, case(), layer=layer, arm="opposite_pair_state", replacement=donor
    )
    assert torch.equal(edited["actual"], donor)
    assert torch.equal(edited["h0"], captured["states"][layer])
    assert row["raw_text"] != baseline["raw_text"]
    assert row["evaluation_role"] == science.ROLE
    assert row["site_arm"] == "opposite_pair_state"
    assert model.actual_generation_calls == 3
    assert science.base.hook_inventory(model) == before


def test_private_native_clones_leave_frozen_globals_and_bytecode_unchanged():
    old = science.frozen.own.generate_native
    assert science.native_single.__code__ is old.__code__
    assert science.native_single.__globals__ is not old.__globals__
    assert old.__globals__["checked_layer"] is science.frozen.own.checked_layer
    assert science.native_single.__globals__["checked_layer"] is science.checked_layer
    assert old.__globals__["ROLE"] != science.ROLE


@pytest.mark.parametrize("bad", [True, 7.0, "7", 47, 55, 63, 64, None])
def test_invalid_or_completed_site_fails_before_generation(bad):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_site(
            model, Processor(), case(), layer=bad, arm="identity", replacement=None
        )
    assert model.actual_generation_calls == 0


def test_layer_zero_donor_identical_is_noop_and_requires_no_random_search():
    state = torch.ones(5120, dtype=torch.bfloat16)
    posts, receipts = science.frozen.make_posts(
        state, state.clone(), science.base.frozen_random_directions(), donor_case_id="clean"
    )
    assert all(torch.equal(value, state) for value in posts.values())
    assert all(value["actual_l2"] == 0.0 for value in receipts.values())


def test_alias_keeps_physical_evidence_but_explicitly_has_zero_new_calls():
    model, processor = Model(), Processor()
    _, captured = science.generate_baseline(model, processor, case())
    actual, _ = science.generate_site(
        model, processor, case(), layer=0, arm="identity", replacement=captured["states"][0]
    )
    alias = science.alias_row(actual, layer=0, arm="opposite_pair_state", geometry={"test": True})
    assert alias["generation_calls"] == 0
    assert alias["alias_of_condition_key"] == actual["condition_key"]
    assert alias["raw_text"] == actual["raw_text"]
    assert alias["generated_token_ids"] == actual["generated_token_ids"]
    with pytest.raises(ValueError):
        science.alias_row(alias, layer=0, arm="RD_19101", geometry={})
    assert model.actual_generation_calls == 2


def test_fixed_inventory_counts_views_not_independent_questions():
    attempts = science.planned_attempts([{"case_id": "trap"}, {"case_id": "clean"}])
    assert len(attempts) == 62
    assert sum(a["arm"] == "shared_baseline" for a in attempts) == 2
    for item in attempts:
        item["status"] = "completed" if item["arm"] == "shared_baseline" else "unavailable"
    summary = science.evaluate(
        [], attempts, complete=True, identity=True, source=True, weights=True, restoration=True
    )
    assert summary["n_unique_inputs"] == 2
    assert summary["n_site_views"] == 12
    assert summary["n_unavailable_conditions"] == 60
    assert all(s["answer"] is None for s in summary["strata"])
    assert summary["completed_site_regeneration_calls"] == 0
    assert summary["SAE_loaded"] is False
    assert summary["maximum_layer_influence_established"] is False
    incomplete = copy.deepcopy(attempts)
    incomplete[-1]["status"] = "not_run"
    assert (
        science.evaluate(
            [],
            incomplete,
            complete=True,
            identity=True,
            source=True,
            weights=True,
            restoration=True,
        )["causal_protocol_gate"]
        is False
    )

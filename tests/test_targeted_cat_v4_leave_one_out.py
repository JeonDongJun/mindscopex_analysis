"""Literal-v4 own-coefficient geometry, actual native CPU observations and dedup."""

import copy

import pytest
import torch
from test_targeted_type_bank_layer_causal import Model, Processor

from experiments.jobs import targeted_cat_v4_leave_one_out as science


def toy_case():
    return {
        "case_id": science.TRAP,
        "condition": "trap",
        "prompt": "CPU toy only\nAnswer:",
        "correct_answer": "0",
        "lure_answer": "1",
    }


@pytest.fixture
def geometry():
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    directions = {}
    for index, fid in enumerate(science.FEATURES):
        d = torch.zeros(5120)
        d[index] = 1
        directions[fid] = d
    return h0, directions, science.v4.frozen_random_directions()


def test_fixed_all24_native_only_one_DISC_not_minimum_set():
    cases = [{"case_id": cid} for cid in science.v4.CASE_IDS]
    slots = science.planned_attempts(cases)
    assert len(slots) == 127
    assert len({(s["case_id"], s["arm"]) for s in slots}) == 127
    assert len([s for s in slots if s["arm"].startswith("omit_")]) == 120
    assert all(s["case_id"] == science.TRAP for s in slots[4:])
    assert len(science.FEATURES) == 24 and science.ALPHA == 1.25
    assert science.v4.POLICY["do_sample"] is False
    assert "not" in science.LIMIT.lower() and "minimal" in science.LIMIT


def test_same_source_required_not_subset_or_reordered():
    with pytest.raises(ValueError, match="All_four"):
        science.planned_attempts([{"case_id": science.TRAP}])
    with pytest.raises(ValueError, match="All_four"):
        science.planned_attempts([{"case_id": cid} for cid in reversed(science.v4.CASE_IDS)])


def test_positive_own_coefficients_omission_and_negative_retention(geometry):
    h0, directions, random = geometry
    sparse = {science.FEATURES[0]: 4.0, 35159: 2.0, science.FEATURES[1]: -100.0}
    posts, receipt = science.make_posts(h0, sparse, directions, random)
    assert posts["bridge_full24"][0].item() == -5.0
    assert posts[f"omit_{science.FEATURES[0]}"][0].item() == 0.0
    assert posts["omit_35159"][11].item() == 0.0
    assert all(post.dtype == torch.bfloat16 for post in posts.values())
    assert all(post[1].item() == 0 for arm, post in posts.items() if "__RD_" not in arm)
    assert receipt["omit_35159"]["nominal_feature_ids"] == [
        f for f in science.FEATURES if f != 35159
    ]
    assert all(f["feature_id"] != 35159 for f in receipt["omit_35159"]["active_features"])
    assert all(f["activation"] > 0 for f in receipt["omit_35159"]["active_features"])


def test_rounded_unit_delta_scaled_not_raw_decoder_strength(geometry):
    h0, directions, random = geometry
    h0[0] = 128
    posts, receipt = science.make_posts(h0, {science.FEATURES[0]: 0.6}, directions, random)
    unit, _ = science.v4.canonical_unit(
        h0, {science.FEATURES[0]: 0.6}, directions, science.FEATURES
    )
    expected = science.v4.scaled_post(h0, (unit.float() - h0.float()).contiguous(), 1.25)
    assert torch.equal(posts["bridge_full24"], expected)
    raw = (h0.float() - 1.25 * 0.6 * directions[science.FEATURES[0]]).bfloat16()
    assert not torch.equal(expected, raw)
    assert receipt[f"omit_{science.FEATURES[-1]}"]["alpha1_actual_l2"] == 0.5


def test_each_candidate_random_and_full_control_matches_realized_norm(geometry):
    h0, directions, random = geometry
    posts, receipt = science.make_posts(
        h0, {science.FEATURES[0]: 4.0, 35159: 2.0}, directions, random
    )
    for fid in science.FEATURES:
        arm = f"omit_{fid}"
        target = science.v4.physical_norm(posts[arm].float() - h0.float())
        assert receipt[arm]["actual_l2"] == target
        for control in (arm + "__matched_full", *(arm + f"__RD_{s}" for s in science.SEEDS)):
            assert receipt[control]["target_l2"] == target
            assert receipt[control]["actual_l2"] == science.v4.physical_norm(
                posts[control].float() - h0.float()
            )
            assert receipt[control]["relative_gap"] <= 0.03
            assert receipt[control]["outcomes_read_for_selection"] is False


def test_dedup_exact_state_never_only_same_norm(geometry):
    h0, directions, random = geometry
    posts, receipt = science.make_posts(h0, {science.FEATURES[0]: 4.0}, directions, random)
    cases = [{"case_id": cid} for cid in science.v4.CASE_IDS]
    archive = {"frozen_actual": posts["omit_35159"].clone()}
    plan = science.scheduling_plan(cases, posts, receipt, archive)
    # Current mandatory full bridge overrides the same archived state.
    inactive = next(s for s in plan if s["arm"] == "omit_10174")
    assert inactive["planned_execution"] == "current_exact_alias"
    assert inactive["reference_arm"] in {"bridge_full24", "bridge_without35159"}
    alternate = copy.deepcopy(posts)
    alternate["omit_10174"] = alternate["omit_10174"].roll(1)
    assert science.v4.physical_norm(alternate["omit_10174"]) == science.v4.physical_norm(
        posts["omit_10174"]
    )
    changed = science.scheduling_plan(cases, alternate, receipt, archive)
    assert (
        next(s for s in changed if s["arm"] == "omit_10174")["planned_execution"]
        == "actual_current_generation"
    )


@pytest.mark.parametrize("replacement", [None, torch.full((5120,), -4.0, dtype=torch.bfloat16)])
def test_actual_v4_native_cache_head_and_final_prompt_only_capture(replacement):
    model, processor = Model(), Processor()
    hooks = science.causal.hook_inventory(model)
    row, captured = science.generate_actual(model, processor, toy_case(), "baseline", replacement)
    assert row["actual_capture_calls_this_condition"] == model.actual_generation_calls == 1
    assert row["first_head_logits"]["head_logits_dtype"] == "torch.bfloat16"
    assert row["first_head_logits"]["global_argmax_token_id"] == row["generated_token_ids"][0]
    assert row["historical_source_head_inputs_available"] is False
    assert row["first_head_input_sha256"] == science.v4.tensor_digest(captured["head_input"])
    assert torch.equal(captured["post"], captured["h0"] if replacement is None else replacement)
    assert science.causal.hook_inventory(model) == hooks and "generate" not in model.__dict__


def test_actual_identity_output_and_head_same_without_extra_forward():
    model, processor = Model(), Processor()
    row, captured = science.generate_actual(model, processor, toy_case(), "baseline")
    identity, second = science.generate_actual(
        model, processor, toy_case(), "identity", captured["h0"]
    )
    assert identity["raw_text"] == row["raw_text"]
    assert identity["generated_token_ids"] == row["generated_token_ids"]
    assert identity["first_head_logits"] == row["first_head_logits"]
    assert torch.equal(second["head_input"], captured["head_input"])
    assert model.actual_generation_calls == 2


@pytest.mark.parametrize("field", ["raw_text", "generated_token_ids", "prompt_token_ids"])
def test_changed_source_behavior_or_prefix_fails_bridge(field):
    model, processor = Model(), Processor()
    row, captured = science.generate_actual(model, processor, toy_case(), "baseline")
    source = copy.deepcopy(row)
    source[field] = "changed" if field == "raw_text" else [88]
    with pytest.raises(ValueError, match="Native_source"):
        science.verify_source_baseline(row, captured, source, captured["h0"])


def test_changed_actual_own_h0_fails_bridge():
    model, processor = Model(), Processor()
    row, captured = science.generate_actual(model, processor, toy_case(), "baseline")
    with pytest.raises(ValueError, match="Native_source"):
        science.verify_source_baseline(row, captured, row, captured["h0"] + 1)


@pytest.mark.parametrize("gate", ["complete", "source", "identity", "weights", "restored"])
def test_failed_protocol_gate_cannot_be_success_or_unavailable_zero(gate):
    kwargs = dict(complete=True, source=True, identity=True, weights=True, restored=True)
    kwargs[gate] = False
    attempts = science.planned_attempts([{"case_id": cid} for cid in science.v4.CASE_IDS])
    for slot in attempts:
        slot["status"] = "unavailable"
    summary = science.evaluate([], attempts, {}, **kwargs)
    assert summary["causal_protocol_gate"] is False
    assert summary["results"][0]["LOFO"]["answer"] is None
    assert summary["independent_causal_inputs"] == 1

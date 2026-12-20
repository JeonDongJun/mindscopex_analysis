import copy

import pytest
import torch

from experiments.jobs import focused_route_phases_20261007 as job
from scripts import prepare_focused_route_phases_20261007 as builder


def test_twelve_inputs_exactly_120_once_compute_conditions():
    attempts = job.planned_attempts([{"case_id": str(index)} for index in range(12)])
    assert len(attempts) == 120
    assert len({(a["case_id"], a["arm"]) for a in attempts}) == 120
    assert {a["arm"] for a in attempts} == {
        "baseline",
        "identity",
        "decode_only:K24",
        "prefill_and_decode:K24",
        *(phase + ":RD_" + str(seed) for phase in job.PHASES for seed in job.SEEDS),
    }


def test_old_decode_only_namespace_unchanged():
    assert job.old.PHASES == ("decode_only",)
    assert len(job.old.planned_attempts([{"case_id": "x"}])) == 6
    assert job._BOUND["JOB"] == job.JOB
    assert job._BOUND["PHASES"] == ("decode_only", "prefill_and_decode")


def test_decode_does_not_edit_the_first_generation():
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    post, receipt = job.step_post(
        h0,
        phase="decode_only",
        arm="K24",
        step=0,
        sae=None,
        bank=None,
        directions=None,
        random_directions=None,
    )
    assert torch.equal(post, h0)
    assert receipt["applied"] is False


def test_first_token_capable_branch_encodes_prefill(monkeypatch):
    def observe(h0, sae):
        raise RuntimeError("prefill_encoding_reached")

    monkeypatch.setattr(job.own, "canonical_layer_encode", observe)
    with pytest.raises(RuntimeError, match="prefill_encoding_reached"):
        job.step_post(
            torch.zeros(5120, dtype=torch.bfloat16),
            phase="prefill_and_decode",
            arm="K24",
            step=0,
            sae=None,
            bank=None,
            directions=None,
            random_directions=None,
        )


def base_asset():
    return {
        "bank_authority": {"source_run": {"archive_sha256": "a" * 64}},
        "phases": ["decode_only"],
        "expected_condition_slots": 72,
        "run_name": "original",
        "evaluation_role": "original",
        "bank": {"feature_ids": [1, 2], "alpha": 1.25},
    }


def test_expansion_preserves_original_authority_and_features():
    original = base_asset()
    before = copy.deepcopy(original)
    asset = builder.expanded_asset(original)
    assert original == before
    assert asset["original_protocol_asset"] == original
    assert asset["bank"] == original["bank"]
    assert asset["expected_condition_slots"] == 120
    assert asset["timing_choice_conditioned_on_original_first_digit_errors"] is True
    assert asset["independent_final_test"] is False
    assert asset["original_decode_authority_modified"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("phases", ["decode_only"]),
        ("expected_condition_slots", 72),
        ("independent_final_test", True),
        ("original_decode_authority_modified", True),
        ("bank", {"feature_ids": [3, 4]}),
    ],
)
def test_prospective_recipe_change_rejected(monkeypatch, field, value):
    monkeypatch.setattr(builder.old, "validate_asset", lambda original, anchors, root: None)
    asset = builder.expanded_asset(base_asset())
    asset[field] = value
    with pytest.raises(ValueError, match="Exact_prospective_two_timing"):
        builder.validate_asset(asset, {})

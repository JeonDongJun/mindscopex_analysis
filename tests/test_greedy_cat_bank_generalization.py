"""CPU-only frozen-bank geometry and free-answer recount regressions."""

import math

import pytest
import torch

from experiments.jobs import greedy_cat_bank_generalization as science
from mindscopex_analysis.qwen_scope import QwenScopeSAE


@pytest.fixture
def vectors():
    h0 = torch.zeros(5120, dtype=torch.bfloat16)
    directions = {}
    for index, feature in enumerate(science.FEATURES):
        direction = torch.zeros(5120)
        direction[index] = 1.0
        directions[feature] = direction
    return h0, directions


def test_fixed_protocol_has_no_sampler_and_no_bank_selection():
    assert science.ALPHA == 1.25
    assert len(science.FEATURES) == len(set(science.FEATURES)) == 24
    assert science.POLICY["do_sample"] is False
    assert science.POLICY["max_new_tokens"] == 64
    assert science.POLICY["enable_thinking"] is False
    assert len(science.SAE_REVISION) == 40
    assert len(science.SAE_FILE_SHA) == 64


def test_own_positive_coefficients_only(vectors):
    h0, directions = vectors
    sparse = {science.FEATURES[0]: 4.0, 35159: 2.0, science.FEATURES[1]: -9.0}
    posts, receipts = science.make_posts(h0, sparse, directions)
    assert posts["full24"][0].item() == -5.0
    assert posts["full24"][1].item() == 0.0
    assert len(receipts["full24"]["active_features"]) == 2
    assert [f["feature_id"] for f in receipts["without35159"]["active_features"]] == [
        science.FEATURES[0]
    ]
    assert posts["without35159"][11].item() == 0.0
    assert posts["identity"].dtype == torch.bfloat16
    assert torch.equal(posts["identity"], h0)


def test_alpha_scales_actual_unit_rounding_not_raw_decoder(vectors):
    h0, directions = vectors
    h0[0] = 128.0
    posts, _ = science.make_posts(h0, {science.FEATURES[0]: 0.6}, directions)
    # alpha1 is already rounded: (128-.6)->127.5; alpha1.25 stays127.5.
    assert posts["full24"][0].item() == 127.5
    raw = (h0.float() - 1.25 * 0.6 * directions[science.FEATURES[0]]).bfloat16()
    assert not torch.equal(posts["full24"], raw)


def test_same_norm_control_and_rd_use_actual_physical_norm(vectors):
    h0, directions = vectors
    posts, receipts = science.make_posts(h0, {science.FEATURES[0]: 4.0, 35159: 2.0}, directions)
    for arm in ("same_norm_full24", "RD_19101", "RD_19102", "RD_19103"):
        g = receipts[arm]
        assert g["available"]
        assert math.isclose(g["actual_l2"], science.physical_norm(posts[arm].float() - h0.float()))
        assert g["relative_gap"] <= 0.03
    assert receipts["same_norm_full24"]["target_l2"] == receipts["without35159"]["actual_l2"]
    assert receipts["same_norm_full24"]["active_count_matched"] is False
    for seed in science.SEEDS:
        assert receipts[f"RD_{seed}"]["outcomes_read"] is False
        assert receipts[f"RD_{seed}"]["target_l2"] == receipts["full24"]["actual_l2"]


def test_inactive_bank_is_explicit_noop_not_injected_direction(vectors):
    h0, directions = vectors
    posts, receipts = science.make_posts(h0, {}, directions)
    assert all(torch.equal(p, h0) for p in posts.values())
    assert all(g["available"] for g in receipts.values())
    assert receipts["full24"]["active_features"] == []
    assert receipts["full24"]["actual_l2"] == 0.0


def test_negative_or_nonfinite_inputs_fail_before_intervention(vectors):
    h0, directions = vectors
    with pytest.raises(ValueError, match="Nonfinite"):
        science.make_posts(h0, {35159: float("inf")}, directions)
    with pytest.raises(ValueError, match="Finite_contiguous"):
        science.make_posts(h0.float(), {}, directions)


def test_controls_are_deterministic_and_have_distinct_seeds(vectors):
    h0, directions = vectors
    sparse = {35159: 2.0}
    p1, r1 = science.make_posts(h0, sparse, directions)
    p2, r2 = science.make_posts(h0, sparse, directions)
    assert r1 == r2
    assert all(torch.equal(p1[k], p2[k]) for k in p1)
    assert not torch.equal(p1["RD_19101"], p1["RD_19102"])


def test_matrix_includes_actual_identity_and_restoration_not_repeated_trials():
    cases = [{"case_id": "a"}, {"case_id": "b"}]
    attempts = science.planned_attempts(cases)
    assert len(attempts) == 36
    assert len({science.row_key(a["phase"], a["case_id"], a["arm"]) for a in attempts}) == 36
    restored = [a for a in attempts if a["phase"] == "bf16_restored"]
    assert {a["arm"] for a in restored} == {"baseline", "identity"}


def test_encoding_uses_current_row_not_other_reference_activations():
    sae = QwenScopeSAE("fixture", 55, torch.eye(3), torch.eye(3), torch.zeros(3), torch.zeros(3), 2)
    refs = [science.CASE_IDS[0], science.CASE_IDS[1]] + [f"r{i}" for i in range(12)]
    anchors = {
        "encoding_reference_case_ids": refs,
        "encoding_reference_states": {cid: torch.tensor([999.0, 998.0, 997.0]) for cid in refs},
    }
    own = torch.tensor([1.0, 3.0, 2.0], dtype=torch.bfloat16)
    expected = {1: 3.0, 2: 2.0}
    assert science.encode_own(own, "never_seen_new_trap", sae, anchors) == expected
    assert science.encode_own(own, science.CASE_IDS[1], sae, anchors) == expected
    anchors["encoding_reference_states"] = {
        cid: -v for cid, v in anchors["encoding_reference_states"].items()
    }
    assert science.encode_own(own, "never_seen_new_clean", sae, anchors) == expected


def test_encoding_has_fourteen_rows_and_prespecified_new_row_zero(monkeypatch):
    refs = list(science.CASE_IDS) + [f"r{i}" for i in range(10)]
    anchors = {
        "encoding_reference_case_ids": refs,
        "encoding_reference_states": {
            cid: torch.tensor([float(i), -float(i)]) for i, cid in enumerate(refs)
        },
    }
    captured = []

    def encode(batch, sae):
        captured.append(batch)
        return batch[:, :1].clone(), torch.ones((len(batch), 1), dtype=torch.int64)

    monkeypatch.setattr(science, "encode_qwen_scope_topk", encode)
    own = torch.tensor([125.0, 127.0], dtype=torch.bfloat16)
    assert science.encode_own(own, "new_case", None, anchors) == {1: 125.0}
    assert captured[-1].shape == (14, 2)
    assert captured[-1].dtype == torch.float32
    assert torch.equal(captured[-1][0], own.float())
    assert science.encode_own(own, science.CASE_IDS[2], None, anchors) == {1: 125.0}
    assert torch.equal(captured[-1][2], own.float())
    assert not torch.equal(captured[-1][0], own.float())


def test_recount_other_rescue_separate_from_prespecified_foil_and_harm():
    cases = [
        {"case_id": cid, "report_scope": "new", "condition": "trap"} for cid in ("a", "b", "c")
    ]
    rows = []
    for cid, before, after in (
        ("a", "lure", "correct"),
        ("b", "other", "correct"),
        ("c", "correct", "invalid"),
    ):
        rows += [
            {"phase": "bf16_initial", "case_id": cid, "arm": arm, "evaluation_label": label}
            for arm, label in (("baseline", before), ("full24", after))
        ]
    attempts = science.planned_attempts(cases)
    for a in attempts:
        a["status"] = "completed"
    result = science.evaluate_summary(
        rows,
        attempts,
        {"cases": cases},
        completed=True,
        identity=True,
        source_bridge=True,
        source_weights=True,
        restoration=True,
    )
    score = next(
        s for s in result["strata"] if s["phase"] == "bf16_initial" and s["arm"] == "full24"
    )
    assert score["planned_cases"] == 3
    assert score["foil_to_correct"] == 1
    assert score["OTHER_to_correct"] == 1
    assert score["correct_to_noncorrect"] == 1


@pytest.mark.parametrize("failed", ["identity", "source_bridge", "source_weights", "restoration"])
def test_any_gate_failure_prevents_scientific_success(failed):
    kwargs = dict(
        completed=True, identity=True, source_bridge=True, source_weights=True, restoration=True
    )
    kwargs[failed] = False
    result = science.evaluate_summary([], [], {"cases": []}, **kwargs)
    assert result["new_context_gate"] is False

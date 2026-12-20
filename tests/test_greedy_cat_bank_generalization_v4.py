"""CPU-only frozen-bank geometry and free-answer recount regressions."""

import math
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import greedy_cat_bank_generalization_v4 as science
from mindscopex_analysis.qwen_scope import QwenScopeSAE


def test_native_generation_wrapper_passes_explicit_cache_and_runs_once():
    """Regression for v3: the observer must accept the REAL generate kwargs."""
    prefix = [11, 12, 13]

    class Tokenizer:
        pad_token_id = 99
        eos_token_id = 99

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            assert messages[-1]["content"] == "What is two minus two?"
            return {"input_ids": torch.tensor([prefix]),
                    "attention_mask": torch.ones((1, 3), dtype=torch.long)}

        def decode(self, ids, **kwargs):
            assert ids.tolist() == [0, 99]
            return "0"

    class Model:
        def __init__(self):
            self.calls = 0

        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.zeros(1))

        def generate(self, **kwargs):
            self.calls += 1
            assert kwargs["use_cache"] is True
            assert kwargs["do_sample"] is False
            assert kwargs["num_beams"] == 1
            assert kwargs["max_new_tokens"] == 64
            return torch.tensor([prefix + [0, 99]])

    model = Model()
    with science.observe_generate(model, prefix, False) as actual:
        response = science.generate_qwen_text_response(
            model, Tokenizer(), science.LureCase(
                "fixture", "numeric_control", "What is two minus two?", "0", "2"
            ), model_id=science.MODEL, enable_thinking=False,
            system_prompt=science.SYSTEM, max_new_tokens=64,
            do_sample=False, seed=42,
            generation_kwargs=science.native_generation_kwargs(),
        )
    assert model.calls == actual["calls"] == 1
    assert actual["prompt_token_ids"] == prefix
    assert actual["generated_token_ids"] == [0, 99]
    assert response.reasoning_tokens == 0
    assert response.hit_max_tokens is False
    assert response.answer_label == "correct"
    assert "generate" not in model.__dict__


def test_missing_explicit_cache_is_rejected_before_native_generation():
    class Model:
        def generate(self, **kwargs):
            raise AssertionError("Native generate must not run for the v3-invalid policy")

    model = Model()
    with pytest.raises(ValueError, match="Actual_native_generation_input_or_policy_changed"):
        with science.observe_generate(model, [1], False):
            model.generate(input_ids=torch.tensor([[1]]), do_sample=False,
                           num_beams=1, max_new_tokens=64)
    assert "generate" not in model.__dict__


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


def test_encoding_has_fourteen_rows_and_prespecified_new_row_zero():
    refs = list(science.CASE_IDS) + [f"r{i}" for i in range(10)]
    anchors = {
        "encoding_reference_case_ids": refs,
        "encoding_reference_states": {
            cid: torch.tensor([float(i), -float(i)]) for i, cid in enumerate(refs)
        },
    }
    captured = []

    class Matrix:
        @property
        def T(self):
            return self

        def double(self):
            return self

        def __rmatmul__(self, batch):
            captured.append(batch)
            return batch[:, :1].clone()

    sae = SimpleNamespace(W_enc=Matrix(), b_enc=torch.zeros(1), top_k=1)
    own = torch.tensor([125.0, 127.0], dtype=torch.bfloat16)
    assert science.encode_own(own, "new_case", sae, anchors) == {0: 125.0}
    assert captured[-1].shape == (14, 2)
    assert captured[-1].dtype == torch.float64
    assert torch.equal(captured[-1][0], own.double())
    assert science.encode_own(own, science.CASE_IDS[2], sae, anchors) == {0: 125.0}
    assert torch.equal(captured[-1][2], own.double())
    assert not torch.equal(captured[-1][0], own.double())


def test_encoder_accumulates_in_fp64_before_fp32_topk():
    sae = QwenScopeSAE(
        "fixture",
        55,
        torch.tensor([[1e8, 1, -1e8], [0, 0, 0]]),
        torch.zeros(3, 2),
        torch.zeros(2),
        torch.zeros(3),
        1,
    )
    refs = list(science.CASE_IDS) + [f"r{i}" for i in range(10)]
    anchors = {
        "encoding_reference_case_ids": refs,
        "encoding_reference_states": {cid: torch.ones(3, dtype=torch.bfloat16) for cid in refs},
    }
    assert science.encode_own(torch.ones(3, dtype=torch.bfloat16), "new_case", sae, anchors) == {
        0: 1.0
    }


def test_decoder_fp64_fixed_order_preserves_cancellation_residual(vectors):
    h0, directions = vectors
    ids = sorted(science.FEATURES[:3])
    for fid, value in zip(ids, (1e8, 1.0, -1e8), strict=True):
        directions[fid].zero_()
        directions[fid][0] = value
    coef = {fid: 1.0 for fid in ids}
    unit, _ = science.canonical_unit(h0, coef, directions, ids)
    assert unit[0].item() == -1.0
    old_unit, _ = science.adaptive_feature_edit(h0, coef, directions, ids, 1.0)
    assert old_unit[0].item() == 0.0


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

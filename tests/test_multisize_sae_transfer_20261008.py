"""Dimension, leakage, transfer gate and physical-hook regression checks."""

from __future__ import annotations

import copy

import pytest
import torch

from experiments.jobs import multisize_sae_transfer_20261008 as science
from experiments.jobs import targeted_type_bank_causal as frozen
from mindscopex_analysis import generation_patching
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_multisize_sae_transfer_20261008 as builder


def entry(layer=23, dimension=4, width=50):
    return {
        "layer_zero_based": layer,
        "feature_namespace": f"own2B/L{layer}",
        "sae_training_model_id": "Qwen/Qwen3.5-2B-Base",
        "d_model": dimension,
        "d_sae": width,
    }


def sparse(ids=(0, 1), values=(3.0, -2.0), layer=23):
    return {
        "indices": list(ids),
        "values": list(values),
        "layer_zero_based": layer,
        "retained_positive": sum(v > 0 for v in values),
        "retained_negative": sum(v < 0 for v in values),
        "retained_zero": sum(v == 0 for v in values),
    }


def pair(pid="p", family="a", split="DISC", kind="premise"):
    return [
        {
            "case_id": pid + "_" + condition,
            "pair_id": pid,
            "semantic_group": family,
            "condition": condition,
            "split": split,
            "primary_type": kind,
            "correct_answer": "0",
            "lure_answer": "50",
            "prompt": "example",
        }
        for condition in ("trap", "clean")
    ]


def behavior(cases):
    return {
        c["case_id"]: {
            "case_id": c["case_id"],
            "valid_complete_answer": True,
            "answer_label": "other" if c["condition"] == "trap" else "correct",
        }
        for c in cases
    }


def bank():
    return [
        {
            "bank_id": "own2B/L23:small",
            "feature_namespace": "own2B/L23",
            "requested_widths": [8, 24],
            "feature_ids": [0, 1],
        }
    ]


@pytest.mark.parametrize("dimension", [2048, 4096, 5120])
def test_dimension_generic_physical_edit(dimension):
    h0 = torch.ones(dimension, dtype=torch.bfloat16)
    decoder = {0: torch.full((dimension,), 0.001), 1: torch.full((dimension,), 0.1)}
    unit, active = science.canonical_unit(h0, {0: 3.0, 1: -2.0}, decoder, [1, 0])
    expected = (h0.double() - 3.0 * decoder[0].double()).bfloat16()
    assert torch.equal(unit, expected)
    assert [r["feature_id"] for r in active] == [0]
    assert science.physical_norm(unit.float() - h0.float()) >= 0


def test_matrix_has_exact_3400_unique_slots_without_outcome_gate():
    cases = [{"case_id": str(i)} for i in range(100)]
    slots = science.planned_attempts(cases, (17, 20, 23))
    assert len(slots) == len({s["key"] for s in slots}) == 3400
    assert sum(s["arm"] == "baseline" for s in slots) == 100
    assert sum(s["arm"] == "identity" for s in slots) == 300
    assert all(s["status"] == "not_run" for s in slots)
    assert slots[101]["key"] == "0|L17|a0.5|K8"


def test_relative_depth_sites_not_copied_absolute_27b_layers():
    assert science.LAYERS[science.native.MODELS["2B"]] == (17, 20, 23)
    assert science.LAYERS[science.native.MODELS["9B"]] == (23, 27, 31)
    assert science.LAYERS[science.native.MODELS["35B-A3B"]] == (29, 34, 39)


def test_feature_fit_excludes_held_cf_numeric_role_and_clean_failures():
    cases = [
        *pair(),
        *pair("held", split="HELD_SAME_FAMILY"),
        *pair("role", kind="role"),
        *pair("badclean"),
        {"case_id": "cf", "condition": "counterfactual", "split": "DISC"},
        {"case_id": "normal", "condition": "numeric_control", "split": "DISC"},
    ]
    rows = behavior(cases)
    rows["badclean_clean"]["answer_label"] = "other"
    fitted = science.eligible_pairs(cases, rows)
    assert [p["pair_id"] for p in fitted] == ["p"]
    encodings = {"p_trap": sparse(values=(3.0, 2.0)), "p_clean": sparse(values=(0.0, 1.0))}
    selected = science.select_banks(cases, rows, encodings, entry())
    assert selected["banks"][0]["feature_ids"] == [0, 1]
    assert selected["banks"][0]["requested_widths"] == [8, 24]
    assert selected["banks"][0]["actual_width"] == 2


def test_heldout_encoding_changes_cannot_change_feature_fit():
    cases = [*pair(), *pair("h", family="held", split="HELD_SAME_FAMILY")]
    rows = behavior(cases)
    own = {"p_trap": sparse(values=(3.0, 2.0)), "p_clean": sparse(values=(0.0, 1.0))}
    first = science.select_banks(cases, rows, own, entry())
    second = science.select_banks(
        cases, rows, {**own, "h_trap": sparse(ids=(49,), values=(1e9,))}, entry()
    )
    assert first == second


def test_equal_family_weighting_not_variant_count_and_stable_id_tie():
    cases = [*pair("a1", "a"), *pair("a2", "a"), *pair("b", "b")]
    encodings = {}
    for case in cases:
        encodings[case["case_id"]] = sparse(
            values=(3.0, 3.0) if case["condition"] == "trap" else (1.0, 1.0)
        )
    selected = science.select_banks(cases, behavior(cases), encodings, entry())
    assert selected["banks"][0]["feature_ids"] == [0, 1]
    ranked = selected["groups"][0]["ranked_features"]
    assert ranked[0]["positive_family_support"] == 2
    assert ranked[0]["equal_family_mean_difference"] == 2.0


def test_lexical_fallback_is_not_largest_contrast_family():
    cases = [*pair("a", "a"), *pair("z", "z")]
    encodings = {
        "a_trap": sparse(ids=(0,), values=(1.0,)),
        "a_clean": sparse(ids=(0,), values=(0.0,)),
        "z_trap": sparse(ids=(1,), values=(100.0,)),
        "z_clean": sparse(ids=(1,), values=(0.0,)),
    }
    selected = science.select_banks(cases, behavior(cases), encodings, entry())
    assert selected["lexical_family_fallback"] is True
    assert selected["used_fit_pair_ids"] == ["a"]
    assert selected["banks"][0]["feature_ids"] == [0]
    assert selected["banks"][0]["scope"] == "family_exploratory"


def test_no_fit_is_explicit_no_banks_not_padding():
    cases = pair(split="HELD_SAME_FAMILY")
    selected = science.select_banks(cases, behavior(cases), {}, entry())
    assert selected["banks"] == []
    assert selected["eligible_pairs"] == []
    assert science.calibration_gate({}, [])["reason"] == "no_eligible_fit_states"


def test_signed_topk_encoder_is_dynamic_and_does_not_mutate_frozen_label():
    sae = QwenScopeSAE("own", 23, torch.eye(4), torch.eye(4), torch.zeros(4), torch.zeros(4), 4)
    h0 = torch.tensor([1.0, 1.0, -0.5, 0.0], dtype=torch.bfloat16)
    before = science.core.ALGORITHM
    result = science.canonical_encode(h0, sae, entry(width=4))
    assert result["indices"] == [0, 1, 3, 2]
    assert result["retained_negative"] == 1
    assert result["values"][-1] == -0.5
    assert "27b" not in result["algorithm"]
    assert result["feature_namespace"] == "own2B/L23"
    assert science.core.ALGORITHM == before


def test_calibration_uses_signed_reconstruction_bias_and_fit_only():
    sae = QwenScopeSAE("own", 23, torch.eye(4), torch.eye(4), torch.zeros(4), torch.zeros(4), 4)
    h0 = torch.tensor([1.0, -2.0, 0.0, 0.5], dtype=torch.bfloat16)
    encoded = science.canonical_encode(h0, sae, entry(width=4))
    metrics = science.calibration(h0, encoded, sae)
    assert metrics["explained_energy"] == 1.0
    assert metrics["cosine_similarity"] == pytest.approx(1.0)
    records = {"fit": metrics, "held": {"finite": False, "explained_energy": -1e9}}
    gate = science.calibration_gate(records, ["fit"])
    assert gate["passed"] is True
    records["fit"]["explained_energy"] = 0.0
    assert science.calibration_gate(records, ["fit"])["passed"] is False


def test_posts_match_frozen_27b_math_at_same_dimension_without_mutation():
    h0 = torch.full((5120,), 0.5, dtype=torch.bfloat16)
    decoder = {0: torch.full((5120,), 0.002), 1: torch.full((5120,), -0.001)}
    encoded, banks = sparse(values=(3.0, -2.0)), bank()
    rd = science.random_directions(5120)
    old_posts, old_receipts = frozen.make_posts(h0, encoded, banks, decoder, rd)
    new_posts, new_receipts = science.make_posts(h0, encoded, banks, decoder, rd, 1.25)
    for arm in old_posts:
        assert torch.equal(old_posts[arm], new_posts[arm])
        assert old_receipts[arm]["actual_l2"] == new_receipts[arm]["actual_l2"]
    assert frozen.ALPHA == 1.25


@pytest.mark.parametrize("alpha", [0.5, 1.25])
def test_random_controls_match_k24_per_alpha_and_noop_is_zero(alpha):
    h0 = torch.ones(4, dtype=torch.bfloat16)
    decoder = {0: torch.full((4,), 0.1), 1: torch.ones(4)}
    posts, receipts = science.make_posts(
        h0, sparse(values=(3.0, -2.0)), bank(), decoder, science.random_directions(4), alpha
    )
    assert torch.equal(posts["K8"], posts["K24"])
    for seed in science.SEEDS:
        r = receipts[f"RD_{seed}"]
        assert r["target_arm"] == "K24"
        assert r["alpha"] == alpha
        if r["available"]:
            assert (
                abs(r["actual_l2"] / receipts["K24"]["actual_l2"] - 1)
                <= science.precision.NORM_RTOL
            )
    posts, receipts = science.make_posts(
        h0, sparse(values=(0.0, -2.0)), bank(), decoder, science.random_directions(4), alpha
    )
    assert all(torch.equal(post, h0) for post in posts.values())
    assert all(r["actual_l2"] == 0.0 for r in receipts.values())


def test_prefill_edit_is_own_model_last_token_once_decode_untouched(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Identity()

    model = Model()
    original = torch.arange(12).view(1, 3, 4).to(torch.bfloat16)
    replacement = torch.full((4,), -5.0, dtype=torch.bfloat16)
    monkeypatch.setattr(science, "get_module", lambda _model, _path: model.block)
    monkeypatch.setattr(generation_patching, "get_module", lambda _model, _path: model.block)
    monkeypatch.setattr(
        science.native.native,
        "strict_chat_inputs",
        lambda *_args: ({"input_ids": torch.tensor([[1, 2, 3]])}, [], False),
    )

    def generate(_model, _processor, case, thinking, model_id):
        assert model_id == science.native.MODELS["2B"] and thinking is False
        result = model.block(original)
        assert torch.equal(result[0, :-1], original[0, :-1])
        assert torch.equal(result[0, -1], replacement)
        decoded = torch.zeros((1, 1, 4), dtype=torch.bfloat16)
        assert torch.equal(model.block(decoded), decoded)
        return {"case_id": case["case_id"], "generation_calls": 1}, {
            "head_input": result[0, -1].clone(),
            "residuals": {},
        }

    monkeypatch.setattr(science.native, "generate_case", generate)
    row, state = science.generate_site(
        model,
        None,
        {"case_id": "x", "prompt": "p"},
        model_id=science.native.MODELS["2B"],
        layer=23,
        hidden_size=4,
        arm="K8",
        replacement=replacement,
    )
    assert torch.equal(state["h0"], original[0, -1])
    assert torch.equal(state["actual"], replacement)
    assert row["prefill_capture_count"] == row["applied_prefill_capture_count"] == 1
    assert not model.block._forward_hooks


def test_bad_dimension_site_and_nonfinite_rejected():
    with pytest.raises(ValueError):
        science.checked_vector(torch.zeros(2048, dtype=torch.bfloat16), torch.bfloat16, 4096)
    with pytest.raises(ValueError):
        science.physical_norm(torch.tensor([float("nan")]))
    with pytest.raises(ValueError):
        science.generate_site(
            None,
            None,
            {},
            model_id=science.native.MODELS["2B"],
            layer=55,
            hidden_size=2048,
            arm="identity",
        )
    with pytest.raises(ValueError):
        science.make_posts(torch.ones(4, dtype=torch.bfloat16), sparse(), bank(), {}, {}, 1.0)


def test_unavailable_slots_are_complete_but_failure_blocks_done_gate():
    attempts = [{"status": "completed"}, {"status": "unavailable"}, {"status": "aliased"}]
    rows = [{"arm": "baseline", "generation_calls": 1}, {"arm": "K24", "generation_calls": 0}]
    result = science.evaluate(
        rows, attempts, complete=True, identity=True, source=True, continuity=True
    )
    assert result["causal_protocol_gate"] is True
    assert result["n_unavailable"] == result["n_aliases"] == result["n_actual_generations"] == 1
    assert result["reasoning_solvability_verified"] is False
    assert (
        science.evaluate(
            rows, attempts, complete=True, identity=True, source=True, continuity=False
        )["causal_protocol_gate"]
        is False
    )


def test_replay_refuses_head_or_actual_output_changes():
    row = {
        "raw_text": "0",
        "prompt_token_ids": [1],
        "generated_token_ids": [2],
        "first_head_logits": {"x": 1.0},
    }
    state = {"head_input": torch.ones(4, dtype=torch.bfloat16)}
    science.verify_replay(row, state, row, state["head_input"])
    changed = copy.deepcopy(row)
    changed["generated_token_ids"] = [3]
    with pytest.raises(ValueError):
        science.verify_replay(changed, state, row, state["head_input"])
    with pytest.raises(ValueError):
        science.verify_replay(row, state, row, torch.zeros(4, dtype=torch.bfloat16))


def test_actual_run_dispatch_full_inventory_unavailable_and_tied_head(monkeypatch, tmp_path):
    """Exercise actual run(), including helper dispatch, final checkpoints and DONE."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(3, 4, dtype=torch.bfloat16)
            self.head = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
            self.head.weight = self.emb.weight

    model = Model()
    cases = [
        {
            "case_id": str(i),
            "condition": "numeric_control",
            "split": "control",
            "primary_type": "relation",
            "prompt": "5",
            "correct_answer": "5",
        }
        for i in range(100)
    ]
    manifest = {"id": science.native.MODELS["2B"], "hidden_size": 4}
    sites = science.LAYERS[manifest["id"]]
    entries = [entry(layer=layer, width=4) for layer in sites]
    asset = {"sites": list(sites), "sae_manifest": {"sites": entries}}
    config = {"run": {"name": "new_mock"}}
    head_input = torch.ones(4, dtype=torch.bfloat16)
    expected_rows = {
        c["case_id"]: {
            "case_id": c["case_id"],
            "arm": "baseline",
            "generation_calls": 1,
            "raw_text": "5",
            "prompt_token_ids": [1],
            "generated_token_ids": [2],
            "first_head_logits": {"margin": 1.0},
            "valid_complete_answer": True,
            "answer_label": "correct",
        }
        for c in cases
    }
    anchors = {
        "baseline_rows": expected_rows,
        "head_inputs": {c["case_id"]: head_input.clone() for c in cases},
        "named_weight_snapshot": science.weight_snapshot(model, model.head),
    }
    saved, tensor_saved = {}, {}
    monkeypatch.setattr(science, "load_toml", lambda _: config)
    monkeypatch.setattr(
        builder, "load_inputs", lambda *_args, **_kwargs: (asset, cases, manifest, anchors)
    )
    monkeypatch.setattr(
        science.native, "load_model", lambda *_args: (model, None, {"model_id": manifest["id"]})
    )
    monkeypatch.setattr(science, "find_output_head", lambda _: ("head", model.head))
    monkeypatch.setattr(
        science, "atomic_json", lambda path, value: saved.update({path.name: copy.deepcopy(value)})
    )
    monkeypatch.setattr(
        science,
        "save_tensor",
        lambda value, path: tensor_saved.update({path.name: copy.deepcopy(value)}),
    )
    sae = QwenScopeSAE("own", 0, torch.eye(4), torch.eye(4), torch.zeros(4), torch.zeros(4), 4)
    monkeypatch.setattr(
        builder, "load_sae", lambda e: (sae, {"feature_namespace": e["feature_namespace"]})
    )

    def baseline(_model, _processor, case, thinking, model_id, layers):
        assert thinking is False and model_id == manifest["id"] and tuple(layers) == sites
        return copy.deepcopy(expected_rows[case["case_id"]]), {
            "head_input": head_input.clone(),
            "residuals": {layer: head_input.clone() for layer in sites},
        }

    def intervention(_model, _processor, case, *, model_id, layer, hidden_size, arm, replacement):
        assert (
            model_id == manifest["id"] and layer in sites and hidden_size == 4 and arm == "identity"
        )
        assert torch.equal(replacement, head_input)
        return copy.deepcopy(expected_rows[case["case_id"]]), {
            "h0": head_input.clone(),
            "actual": replacement.clone(),
            "head_input": head_input.clone(),
        }

    monkeypatch.setattr(science.native, "generate_case", baseline)
    monkeypatch.setattr(science, "generate_site", intervention)
    destination = science.run("unused", tmp_path)
    assert destination == tmp_path / "new_mock"
    summary = saved["summary.json"]
    assert summary["n_planned_conditions"] == 3400
    assert summary["n_actual_generations"] == 400
    assert summary["n_unavailable"] == 3000
    assert summary["n_aliases"] == 0
    assert summary["causal_protocol_gate"] is True
    assert len(tensor_saved["edited_states.pt"]) == 300
    assert len(saved["control_receipts.json"]) == 3300
    assert saved["runtime.json"]["head_dtype_modified"] is False
    assert model.head.weight.data_ptr() == model.emb.weight.data_ptr()

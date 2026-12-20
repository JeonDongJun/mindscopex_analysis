"""CPU geometry, native-generation seam, and source identity regressions."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import targeted_type_bank_causal as science
from mindscopex_analysis.qwen_scope import QwenScopeSAE
from scripts import prepare_targeted_type_bank_causal_20261007 as builder


def banks():
    return [
        {"bank_id": "fixture8", "feature_ids": [0], "requested_widths": [8]},
        {"bank_id": "fixture24", "feature_ids": [0, 1], "requested_widths": [24]},
    ]


def vector(value=0.0, dtype=torch.bfloat16):
    result = torch.zeros(5120, dtype=dtype)
    result[0] = value
    return result


def encoding(values=(2.0, -9.0)):
    return {"indices": [0, 1], "values": list(values)}


def directions():
    return {0: vector(1.0, torch.float32), 1: vector(2.0, torch.float32)}


def test_own_signed_topk_only_positive_bank_coefficients_are_removed():
    h0 = vector()
    posts, receipts = science.make_posts(
        h0, encoding(), banks(), directions(), science.frozen_random_directions()
    )
    assert posts["K24"][0].item() == -2.5
    assert posts["K8"][0].item() == -2.5
    assert receipts["K24"]["active_features"] == [
        {"feature_id": 0, "activation": 2.0, "removed": 2.0}
    ]
    assert all(
        math.isclose(receipts[f"RD_{seed}"]["target_l2"], receipts["K24"]["actual_l2"])
        for seed in science.SEEDS
    )
    assert all(receipts[f"RD_{seed}"]["outcomes_read"] is False for seed in science.SEEDS)
    assert posts["identity"].dtype == torch.bfloat16


def test_short_identical_k8_k24_is_one_arm_not_two_independent_banks():
    bank = {"bank_id": "short", "feature_ids": [0], "requested_widths": [8, 24]}
    assert science.bank_arms([bank]) == {"K24": bank}
    attempts = science.planned_attempts([{"case_id": "a"}], [bank])
    assert [a["arm"] for a in attempts] == [
        "baseline",
        "identity",
        "K24",
        "RD_19101",
        "RD_19102",
        "RD_19103",
    ]


def test_alpha_scales_realized_bf16_unit_delta():
    h0 = vector(128.0)
    posts, _ = science.make_posts(
        h0, encoding((0.6, -9.0)), banks(), directions(), science.frozen_random_directions()
    )
    assert posts["K24"][0].item() == 127.5
    assert (h0.float() - 1.25 * 0.6 * directions()[0]).bfloat16()[0].item() != 127.5


def test_inactive_bank_stays_explicit_noop():
    h0 = vector()
    posts, receipts = science.make_posts(
        h0, encoding((0.0, -9.0)), banks(), directions(), science.frozen_random_directions()
    )
    assert all(torch.equal(post, h0) for post in posts.values())
    assert all(r["available"] for r in receipts.values())
    assert receipts["K24"]["active_features"] == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_signed_coefficient_rejected_not_hidden_by_relu(value):
    with pytest.raises(ValueError, match="Typed_finite_signed"):
        science.make_posts(
            vector(),
            encoding((value, -9.0)),
            banks(),
            directions(),
            science.frozen_random_directions(),
        )


def test_random_directions_are_prespecified_stable_and_not_aliased():
    first, second = science.frozen_random_directions(), science.frozen_random_directions()
    assert set(first) == {19101, 19102, 19103}
    assert all(torch.equal(first[s], second[s]) for s in first)
    assert not torch.equal(first[19101], first[19102])


@pytest.mark.parametrize("field", ["prompt_token_ids", "generated_token_ids", "raw_text"])
def test_source_prefix_raw_and_full_answer_tokens_must_match(field):
    baseline = {
        "prompt_token_ids": [10],
        "generated_token_ids": [1, 99],
        "raw_text": "1",
        "enable_thinking": False,
        "generation_calls": 1,
    }
    expected = {**baseline, field: "changed" if field == "raw_text" else [123]}
    with pytest.raises(ValueError, match="Native_source_OFF"):
        science.verify_baseline(baseline, {"h0": vector()}, expected, vector())


def test_source_state_bit_exact_gate_and_unknown_head_fields_stay_unknown():
    baseline = {
        "prompt_token_ids": [10],
        "generated_token_ids": [1, 99],
        "raw_text": "1",
        "enable_thinking": False,
        "generation_calls": 1,
    }
    assert science.verify_baseline(baseline, {"h0": vector()}, baseline, vector()).startswith(
        "exact"
    )
    with pytest.raises(ValueError, match="L55_h0_changed"):
        science.verify_baseline(baseline, {"h0": vector(1)}, baseline, vector())


def test_available_firsthead_evidence_must_match():
    baseline = {
        "prompt_token_ids": [10],
        "generated_token_ids": [1, 99],
        "raw_text": "1",
        "enable_thinking": False,
        "generation_calls": 1,
        "first_head_logits": {"foo": 1},
    }
    with pytest.raises(ValueError, match="first_head_logits"):
        science.verify_baseline(
            baseline, {"h0": vector()}, {**baseline, "first_head_logits": {"foo": 2}}, vector()
        )
    with pytest.raises(ValueError, match="first_head_input"):
        science.verify_baseline(
            baseline, {"h0": vector(), "head_input": vector(1)}, baseline, vector(), vector(2)
        )


class Processor:
    pad_token_id = 99
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": torch.tensor([[10, 11, 12]])}

    def encode(self, text, **kwargs):
        return [int(text)]

    def decode(self, ids, **kwargs):
        return str(ids[0])


class NativeDummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(56)]
        )
        self.embedding = torch.nn.Embedding(100, 5120, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(5120, 100, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[0, 0] = -1
            self.lm_head.weight[1, 0] = 1
        self.generation_config = SimpleNamespace(eos_token_id=99)
        self.calls = 0
        self.eval()
        self.requires_grad_(False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head

    def generate(self, **kwargs):
        assert kwargs["use_cache"] is True  # v3 regression: REAL kwargs, not ledger.
        assert kwargs["do_sample"] is False
        assert kwargs["num_beams"] == 1
        assert kwargs["max_new_tokens"] == 64
        self.calls += 1
        ids = kwargs["input_ids"]
        hidden = torch.zeros((1, ids.shape[1], 5120), dtype=torch.bfloat16)
        hidden[:, :, 0] = 1.0
        hidden = self.model.language_model.layers[55](hidden)
        logits = self.lm_head(hidden)
        answer = int(logits[0, -1].argmax())
        return torch.cat([ids, torch.tensor([[answer, 99]])], dim=1)


def test_complete_native_cpu_smoke_baseline_identity_physical_edit_and_cleanup(
    tmp_path, monkeypatch
):
    model = NativeDummy()
    processor = Processor()
    case = {
        "case_id": "fixture",
        "pair_id": "pair",
        "primary_type": "premise",
        "condition": "trap",
        "split": "discovery",
        "semantic_group": "family",
        "prompt": "A premise problem",
        "correct_answer": "0",
        "lure_answer": "1",
    }
    source, saved = science.native.generate_case(model, processor, case, False, science.MODEL, [55])
    model.calls = 0
    sae = QwenScopeSAE(
        "fixture",
        55,
        torch.stack([vector(2, torch.float32), vector(-9, torch.float32)]),
        torch.stack(list(directions().values()), dim=1),
        torch.zeros(2),
        torch.zeros(5120),
        2,
    )
    fit = science.canonical_encode(saved["residuals"][55], sae)
    asset = {
        "cases": [case],
        "banks": banks(),
        "bank_scope": "family_exploratory_candidate",
        "primary_type": "premise",
        "behavior_gate": "A_designated_foil",
        "stage": "discovery_causal",
        "model_manifest": {},
        "source_named_weight_snapshot": None,
        "source_OFF_rows": {"fixture": source},
        "source_fit_encodings": {"fixture": fit},
        "sae_checkpoint_receipt": {"repo_id": "fixture", "revision": "fixture"},
    }
    anchors = {
        "feature_ids": torch.tensor([0, 1]),
        "decoder_vectors": sae.W_dec,
        "h0_by_case": {"fixture": saved["residuals"][55]},
        "head_input_by_case": {"fixture": saved["head_input"]},
        "RD_directions": science.frozen_random_directions(),
    }
    monkeypatch.setattr(science, "load_toml", lambda path: {"run": {"name": "fixture"}})
    monkeypatch.setattr(science, "validate_provenance_assets", lambda *a: {})
    monkeypatch.setattr(builder, "load_inputs", lambda *a, **k: (asset, anchors))
    monkeypatch.setattr(builder, "verify_source_model", lambda *a: None)
    monkeypatch.setattr(science.native, "load_model", lambda *a: (model, processor, {}))
    monkeypatch.setattr(science, "load_local_pinned_sae", lambda *a: (sae, {"fixture": True}))
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "fixture")
    original = science.hook_inventory(model)
    destination = science.run("fixture", tmp_path)
    assert science.hook_inventory(model) == original
    assert model.get_output_embeddings().weight.dtype == torch.bfloat16
    assert model.calls == 7
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["causal_protocol_gate"] is True
    assert summary["n_generated_conditions"] == 7
    rows = json.loads((destination / "response_ledger.json").read_bytes())
    labels = {r["arm"]: r["answer_label"] for r in rows}
    assert labels["baseline"] == labels["identity"] == "lure"
    assert labels["K8"] == labels["K24"] == "correct"
    assert sum(r["arm"] == "baseline" for r in rows) == 1


@pytest.mark.parametrize("failure", ["identity", "source", "weights", "restoration"])
def test_causal_gate_requires_every_technical_identity_gate(failure):
    asset = {
        "cases": [],
        "banks": banks(),
        "bank_scope": "family_exploratory_candidate",
        "primary_type": "premise",
        "behavior_gate": "B_OTHER",
        "stage": "discovery_causal",
    }
    flags = dict(completed=True, identity=True, source=True, weights=True, restoration=True)
    flags[failure] = False
    assert science.evaluate([], [], asset, **flags)["causal_protocol_gate"] is False

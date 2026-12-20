from __future__ import annotations

import copy
import hashlib
import io
import json
from dataclasses import replace

import pytest
import torch

from experiments.jobs import sae_precision_bridge as precision
from experiments.jobs import sae_strength_precision_curve as curve
from mindscopex_analysis.generation import QwenTextResponse
from scripts.append_greedy_fresh_transfer_20261006 import render_toml


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(56)]
        )
        self.embedding = torch.nn.Embedding(2, 5120, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(5120, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.lm_head.weight.zero_()
            self.lm_head.weight[0, 0] = 1
            self.lm_head.weight[1, 0] = 1
            self.lm_head.weight[1, 1] = 0.00390625
            self.lm_head.weight[1, 2] = 0.1015625

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head


class ToyTokenizer:
    def encode(self, text, **_kwargs):
        return [0 if text == "0" else 1]


def fixture_inputs():
    model, anchors, cases = ToyModel(), {"states": {}, "deltas": {}}, []
    for index, (cid, condition) in enumerate(zip(curve.CASE_IDS, curve.CONDITIONS, strict=True)):
        h0 = torch.zeros(5120, dtype=torch.bfloat16)
        h0[0], h0[1], h0[2] = 1, int(index == 0), int(index != 1)
        delta = torch.zeros(5120, dtype=torch.float32)
        delta[2] = -int(index == 0)
        replacement = curve.physical_replacement(h0, delta, 1.0)
        anchors["states"][cid], anchors["deltas"][cid] = h0, delta
        cases.append(
            {
                "case_id": cid,
                "condition": condition,
                "prompt": "Example\nAnswer:",
                "correct_answer": "0" if index < 2 else "50",
                "lure_answer": "50" if index < 2 else "0",
                "source_prompt_token_ids": [1],
                "h0_sha256": curve.tensor_digest(h0),
                "actual_delta_sha256": curve.tensor_digest(delta),
                "replacement_sha256": curve.tensor_digest(replacement),
            }
        )
    control = precision.PrecisionController(model)
    snapshots = [
        {"phase": curve.PHASES[0], **control.original},
        {"phase": curve.PHASES[1], **control.fp32()},
        {"phase": curve.PHASES[2], **control.restore()},
    ]
    source_rows = []
    for case in cases:
        cid = case["case_id"]
        ids = [ToyTokenizer().encode(case[key])[0] for key in ("correct_answer", "lure_answer")]
        for arm in curve.SOURCE_ARMS:
            h = anchors["states"][cid]
            if arm == "fixed_alpha1":
                h = curve.physical_replacement(h, anchors["deltas"][cid], 1.0)
            with precision.first_head_logits(model.lm_head, *ids) as logits:
                output = model.lm_head(h.view(1, 1, -1))
            raw = ("0" if int(output.argmax()) == 0 else "50") + "<|im_end|>"
            source_rows.append(
                {"case_id": cid, "arm": arm, "raw_text": raw, "first_token_logits": dict(logits)}
            )
    asset = {
        "evaluation_role": curve.ROLE,
        "source_system_prompt": curve.SYSTEM,
        "cases": cases,
        "amplitudes": list(curve.AMPLITUDES),
        "feature_selection_allowed": False,
        "automatic_amplitude_selection": False,
        "independent_generalization": False,
        "source_bf16_replication": source_rows,
        "source_weight_snapshots": snapshots,
    }
    config = {
        "run": {"name": curve.NAME, "job": "sae_strength_precision_curve"},
        "model": {"id": curve.MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "system_prompt": curve.SYSTEM,
            "seeds": [42],
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": 64,
        },
        "probe": {"cohort_path": "cases.json"},
        "strength_precision": {
            "anchor_path": "anchors.pt",
            "amplitudes": list(curve.AMPLITUDES),
            "phases": list(curve.PHASES),
            "head_only": True,
            "SAE_reencoding": False,
            "automatic_amplitude_selection": False,
        },
    }
    model.curve_states = anchors["states"]
    stream = io.BytesIO()
    torch.save(anchors, stream)
    return config, asset, anchors, model, stream.getvalue()


def fake_generation(model, tokenizer, case, **_kwargs):
    state = model.curve_states[case.case_id].view(1, 1, -1).clone()
    hidden = model.model.language_model.layers[55](state)
    token = int(model.lm_head(hidden)[0, -1].argmax())
    answer = "0" if token == 0 else "50"
    return QwenTextResponse(
        model_id=curve.MODEL,
        case_id=case.case_id,
        family=case.family,
        enable_thinking=False,
        prompt=case.prompt,
        correct_answer=case.correct_answer,
        lure_answer=case.lure_answer,
        raw_text=answer + "<|im_end|>",
        thinking="",
        answer=answer,
        answer_label="other",
        input_tokens=1,
        output_tokens=2,
        elapsed_seconds=0.01,
        seed=42,
        hit_max_tokens=False,
        reasoning_tokens=0,
    )


def install_run(tmp_path, monkeypatch, *, config=None, asset=None, model=None, raw_anchor=None):
    defaults = fixture_inputs()
    config = copy.deepcopy(config if config is not None else defaults[0])
    asset = copy.deepcopy(asset if asset is not None else defaults[1])
    model = model if model is not None else defaults[3]
    raw_anchor = raw_anchor if raw_anchor is not None else defaults[4]
    for relative, raw in (
        (config["probe"]["cohort_path"], json.dumps(asset).encode()),
        (config["strength_precision"]["anchor_path"], raw_anchor),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    config["strength_precision"]["anchor_sha256"] = hashlib.sha256(raw_anchor).hexdigest()
    config_path = tmp_path / "submitted.toml"
    config_path.write_text(render_toml(config), encoding="utf8")
    monkeypatch.setattr(curve, "ROOT", tmp_path)
    monkeypatch.setattr(curve, "validate_provenance_assets", lambda *_a: {})
    monkeypatch.setattr(
        curve, "load_qwen_text_generation_model", lambda *_a, **_k: (model, ToyTokenizer())
    )
    monkeypatch.setattr(curve, "runtime_backend", lambda *_a: {"CPU_mock": True})
    monkeypatch.setattr(
        curve, "prepare_qwen_inputs", lambda *_a, **_k: {"input_ids": torch.tensor([[1]])}
    )
    monkeypatch.setattr(curve, "generate_qwen_text_response", fake_generation)
    monkeypatch.setattr(curve, "clear_device_cache", lambda: None)
    return config_path, config, asset, model


def test_prespecified100_not100_questions():
    attempts = curve.planned_attempts()
    assert len(attempts) == 100
    assert len({(r["phase"], r["case_id"], r["arm"]) for r in attempts}) == 100
    assert [sum(r["phase"] == p for r in attempts) for p in curve.PHASES] == [44, 44, 12]
    assert sum(r["arm"] == "baseline" for r in attempts) == 12
    assert {r["case_id"] for r in attempts} == set(curve.CASE_IDS)
    assert all(r["arm"] in curve.SOURCE_ARMS for r in attempts[:12])


@pytest.mark.parametrize("alpha", curve.AMPLITUDES)
def test_actual_replacement_bf16_quantized_prespecified(alpha):
    _config, _asset, anchors, _model, _raw = fixture_inputs()
    cid = curve.CASE_IDS[0]
    state, delta = anchors["states"][cid], anchors["deltas"][cid]
    actual = curve.physical_replacement(state, delta, alpha)
    assert torch.equal(actual, (state.float() + alpha * delta).bfloat16())
    assert actual.dtype == torch.bfloat16
    if alpha == 1.0:
        assert torch.equal(actual.float() - state.float(), delta)


@pytest.mark.parametrize("alpha", [True, 1, 0.0, 0.7, float("nan"), float("inf")])
def test_unplanned_amplitude_refused(alpha):
    _, _, anchors, _, _ = fixture_inputs()
    cid = curve.CASE_IDS[0]
    with pytest.raises(ValueError):
        curve.physical_replacement(anchors["states"][cid], anchors["deltas"][cid], alpha)
    with pytest.raises(ValueError):
        curve.amplitude_arm(alpha)


@pytest.mark.parametrize(
    "table,key,value",
    [
        ("generation", "seeds", [42.0]),
        ("generation", "do_sample", 0),
        ("generation", "max_new_tokens", 64.0),
        ("model", "layer", 55.0),
        ("strength_precision", "amplitudes", [0.5, 1.0]),
        ("strength_precision", "automatic_amplitude_selection", True),
        ("strength_precision", "SAE_reencoding", True),
    ],
)
def test_immutable_protocol_guard(table, key, value):
    config, asset, anchors, _, _ = fixture_inputs()
    config[table][key] = value
    with pytest.raises(ValueError):
        curve.validate_inputs(config, asset, anchors)


@pytest.mark.parametrize("kind", ["dtype", "delta", "nan", "hash", "source_duplicate"])
def test_input_coordinates_fail_closed(kind):
    config, asset, anchors, _, _ = fixture_inputs()
    cid = curve.CASE_IDS[0]
    if kind == "dtype":
        anchors["states"][cid] = anchors["states"][cid].float()
    elif kind == "delta":
        anchors["deltas"][cid][0] = 0.1
    elif kind == "nan":
        anchors["deltas"][cid][0] = float("nan")
    elif kind == "hash":
        asset["cases"][0]["h0_sha256"] = "0" * 64
    else:
        asset["source_bf16_replication"][0] = asset["source_bf16_replication"][1]
    with pytest.raises(ValueError):
        curve.validate_inputs(config, asset, anchors)


def test_cpu100_actual_conditions_source_replicate_restore(tmp_path, monkeypatch):
    path, _, asset, model = install_run(tmp_path, monkeypatch)
    destination = curve.run(path, tmp_path / "results")
    rows = json.loads((destination / "response_ledger.json").read_bytes())
    summary = json.loads((destination / "summary.json").read_bytes())
    assert len(rows) == 100 and summary["strength_precision_gate"] is True
    assert summary["n_baselines"] == 12 and summary["n_interventions"] == 88
    assert summary["first_bf16_source_raw_and_first_logits_passed"] is True
    assert summary["same_amplitude_physical_state_passed"] is True
    assert summary["automatic_amplitude_selection"] is False
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert not model.lm_head._forward_pre_hooks
    assert not model.model.language_model.layers[55]._forward_hooks
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert asset["source_bf16_replication"][0]["raw_text"] == "50<|im_end|>"


def test_wrong_loaded_weights_block_before_any_generation(tmp_path, monkeypatch):
    config, asset, _, model, raw = fixture_inputs()
    asset["source_weight_snapshots"][0]["non_head_weights_sha256"] = "0" * 64
    path, _, _, _ = install_run(
        tmp_path, monkeypatch, config=config, asset=asset, model=model, raw_anchor=raw
    )
    monkeypatch.setattr(
        curve,
        "generate_qwen_text_response",
        lambda *_a, **_k: pytest.fail(
            "No generation is permitted before the exact source-weight gate"
        ),
    )
    destination = curve.run(path, tmp_path / "results")
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["completed_free_generation_attempts"] == 0
    assert summary["source_weight_identity_passed"] is False
    assert summary["technical_completed"] is False
    assert summary["strength_precision_gate"] is False


def test_replication_mismatch_preserved_not_rerun_or_selected(tmp_path, monkeypatch):
    config, asset, _, model, raw = fixture_inputs()
    asset["source_bf16_replication"][0]["first_token_logits"]["correct_first_logit"] += 0.01
    path, _, _, _ = install_run(
        tmp_path, monkeypatch, config=config, asset=asset, model=model, raw_anchor=raw
    )
    destination = curve.run(path, tmp_path / "results")
    summary = json.loads((destination / "summary.json").read_bytes())
    assert summary["technical_completed"] is True
    assert summary["completed_free_generation_attempts"] == 100
    assert summary["first_bf16_source_raw_and_first_logits_passed"] is False
    assert summary["strength_precision_gate"] is False


@pytest.mark.parametrize("kind", ["invalid", "truncated", "protocol"])
def test_failed_outputs_remain_in100_denominator(tmp_path, monkeypatch, kind):
    path, _, _, _ = install_run(tmp_path, monkeypatch)
    original, calls = fake_generation, 0

    def edited(*args, **kwargs):
        nonlocal calls
        response = original(*args, **kwargs)
        calls += 1
        if calls == 15:
            response = replace(
                response,
                raw_text="not a number" if kind == "invalid" else response.raw_text,
                hit_max_tokens=kind == "truncated",
                reasoning_tokens=1 if kind == "protocol" else 0,
            )
        return response

    monkeypatch.setattr(curve, "generate_qwen_text_response", edited)
    destination = curve.run(path, tmp_path / "results")
    summary = json.loads((destination / "summary.json").read_bytes())
    assert calls == 100 and summary["completed_free_generation_attempts"] == 100
    assert summary["invalid_complete_output"] == 1
    assert summary["strength_precision_gate"] is False


def test_failure_after2_checkpoint_preserves_remaining98(tmp_path, monkeypatch):
    path, _, _, _ = install_run(tmp_path, monkeypatch)
    calls = 0

    def failing(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("technical fixture failure")
        return fake_generation(*args, **kwargs)

    monkeypatch.setattr(curve, "generate_qwen_text_response", failing)
    destination = curve.run(path, tmp_path / "results")
    summary = json.loads((destination / "summary.json").read_bytes())
    attempts = json.loads((destination / "attempt_ledger.json").read_bytes())
    assert summary["completed_free_generation_attempts"] == 2
    assert len(attempts) == 100 and sum(a["status"] == "not_run" for a in attempts) == 98
    assert summary["technical_completed"] is False and summary["strength_precision_gate"] is False

from __future__ import annotations

import copy
import hashlib
import json
from contextlib import contextmanager

import pytest
import torch

from experiments.jobs import sae_precision_bridge as bridge
from mindscopex_analysis.generation import QwenTextResponse
from scripts.append_greedy_fresh_transfer_20261006 import render_toml


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(56)])
        self.embedding = torch.nn.Embedding(2, 5120, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(5120, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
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
    def encode(self, answer, **kwargs):
        return [0 if answer == "0" else 1]


def fixtures():
    anchors, cases = {"states": {}, "deltas": {}}, []
    for index, (cid, condition) in enumerate(zip(bridge.CASE_IDS, bridge.CONDITIONS, strict=True)):
        state = torch.zeros(5120, dtype=torch.bfloat16)
        state[0] = 1
        state[1] = 1 if index == 0 else 0
        state[2] = 0 if index == 1 else 1
        delta = torch.zeros(5120, dtype=torch.float32)
        delta[2] = -1 if index == 0 else 0
        replacement = (state.float() + delta).to(torch.bfloat16)
        anchors["states"][cid], anchors["deltas"][cid] = state, delta
        cases.append({"case_id": cid, "condition": condition, "prompt": "Example\nAnswer:",
                      "correct_answer": "0" if index < 2 else "50",
                      "lure_answer": "50" if index < 2 else "0",
                      "source_raw_text": "0<|im_end|>" if index == 1 else "50<|im_end|>",
                      "source_fixed_raw_text": "0<|im_end|>" if index < 2 else "50<|im_end|>",
                      "source_prompt_token_ids": [1], "h0_sha256": bridge.tensor_digest(state),
                      "actual_delta_sha256": bridge.tensor_digest(delta),
                      "replacement_sha256": bridge.tensor_digest(replacement)})
    asset = {"evaluation_role": bridge.ROLE, "source_system_prompt": bridge.SYSTEM,
             "feature_selection_allowed": False, "cases": cases}
    config = {"run": {"name": bridge.NAME, "job": "sae_precision_bridge"},
              "model": {"id": bridge.MODEL, "layer": 55, "dtype": "bfloat16"},
              "generation": {"system_prompt": bridge.SYSTEM, "do_sample": False,
                             "num_beams": 1, "seeds": [42], "max_new_tokens": 64},
              "probe": {"cohort_path": "cases.json"},
              "precision_bridge": {"anchor_path": "anchors.pt"}}
    return config, asset, anchors


def fake_generation(model, tokenizer, case, **kwargs):
    state = model.bridge_states[case.case_id].view(1, 1, -1).clone()
    hidden = model.model.language_model.layers[55](state)
    token = int(model.lm_head(hidden)[0, -1].argmax())
    number = "0" if token == 0 else "50"
    return QwenTextResponse(model_id=bridge.MODEL, case_id=case.case_id,
                            family=case.family, enable_thinking=False, prompt=case.prompt,
                            correct_answer=case.correct_answer, lure_answer=case.lure_answer,
                            raw_text=number + "<|im_end|>", thinking="", answer=number,
                            answer_label="other", input_tokens=1, output_tokens=2,
                            elapsed_seconds=0.01, seed=42, hit_max_tokens=False,
                            reasoning_tokens=0)


@pytest.fixture
def configured_run(tmp_path, monkeypatch):
    config, asset, anchors = fixtures()
    (tmp_path / "cases.json").write_text(json.dumps(asset), encoding="utf8")
    torch.save(anchors, tmp_path / "anchors.pt")
    config["precision_bridge"]["anchor_sha256"] = hashlib.sha256(
        (tmp_path / "anchors.pt").read_bytes()).hexdigest()
    path = tmp_path / "config.toml"
    path.write_text(render_toml(config), encoding="utf8")
    model = ToyModel()
    model.bridge_states = anchors["states"]
    monkeypatch.setattr(bridge, "ROOT", tmp_path)
    monkeypatch.setattr(bridge, "validate_provenance_assets", lambda *a: {})
    monkeypatch.setattr(bridge, "load_qwen_text_generation_model",
                        lambda *a, **k: (model, ToyTokenizer()))
    monkeypatch.setattr(bridge, "runtime_backend", lambda *a: {"CPU_mock": True})
    monkeypatch.setattr(bridge, "prepare_qwen_inputs", lambda *a, **k: {
        "input_ids": torch.tensor([[1]])})
    monkeypatch.setattr(bridge, "generate_qwen_text_response", fake_generation)
    monkeypatch.setattr(bridge, "clear_device_cache", lambda: None)
    return path, model, config, asset, anchors


def test_exact_fixed_replacements_no_SAE_encoding():
    config, asset, anchors = fixtures()
    replacements = bridge.validate_inputs(config, asset, anchors)
    for cid in bridge.CASE_IDS:
        assert torch.equal(replacements[cid].float() - anchors["states"][cid].float(),
                           anchors["deltas"][cid])
        assert replacements[cid].dtype == torch.bfloat16


@pytest.mark.parametrize("table,key,value", [
    ("model", "layer", 55.0), ("model", "dtype", "float32"),
    ("generation", "do_sample", True), ("generation", "do_sample", 0),
    ("generation", "seeds", [42, 43]), ("generation", "seeds", [42.0]),
    ("generation", "num_beams", True), ("generation", "max_new_tokens", 65),
    ("generation", "system_prompt", "Different"),
])
def test_invalid_policy_refused(table, key, value):
    config, asset, anchors = fixtures()
    config[table][key] = value
    with pytest.raises(ValueError):
        bridge.validate_inputs(config, asset, anchors)


@pytest.mark.parametrize("mutation", ["dtype", "shape", "nan", "delta", "hash", "order"])
def test_frozen_coordinate_tampering_rejected(mutation):
    config, asset, anchors = fixtures()
    cid = bridge.CASE_IDS[0]
    if mutation == "dtype":
        anchors["states"][cid] = anchors["states"][cid].float()
    elif mutation == "shape":
        anchors["states"][cid] = anchors["states"][cid][:-1]
    elif mutation == "nan":
        anchors["deltas"][cid][0] = float("nan")
    elif mutation == "delta":
        anchors["deltas"][cid][0] = 1
    elif mutation == "hash":
        asset["cases"][0]["replacement_sha256"] = "0" * 64
    else:
        asset["cases"].reverse()
    with pytest.raises(ValueError):
        bridge.validate_inputs(config, asset, anchors)


def test_chunk_digest_equivalent_and_dtype_sensitive():
    value = torch.arange(17, dtype=torch.bfloat16)
    assert bridge.tensor_digest(value, chunk_elements=3) == bridge.tensor_digest(value)
    assert bridge.tensor_digest(value) != bridge.tensor_digest(value.float())
    assert bridge.tensor_digest(value.float(), canonical_dtype=torch.bfloat16) == (
        bridge.tensor_digest(value))


def test_head_only_fp32_transition_restore_bit_exact():
    model = ToyModel().eval()
    control = bridge.PrecisionController(model)
    original_embedding = model.embedding.weight.clone()
    converted = control.fp32()
    assert converted["head_dtype"] == "torch.float32"
    model.lm_head(torch.ones(1, 1, 5120, dtype=torch.bfloat16))
    assert torch.equal(model.embedding.weight, original_embedding)
    assert control.restore() == control.original
    assert not model.lm_head._forward_pre_hooks


def test_tied_embedding_refused_without_conversion():
    model = ToyModel()
    model.lm_head.weight = model.embedding.weight
    with pytest.raises(ValueError, match="tied"):
        bridge.PrecisionController(model)
    assert model.embedding.weight.dtype == torch.bfloat16


def test_nonhead_mutation_is_not_silent():
    model = ToyModel()
    control = bridge.PrecisionController(model)
    with torch.no_grad():
        model.embedding.weight[0, 0] += 1
    with pytest.raises(ValueError, match="beyond"):
        control.fp32()
    with pytest.raises(ValueError):
        control.restore()
    assert control.restoration["passed"] is False
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert not model.lm_head._forward_pre_hooks


def test_real_first_logits_bf16_tie_fp32_breaks_without_new_weights():
    model = ToyModel()
    control = bridge.PrecisionController(model)
    hidden = torch.zeros(1, 1, 5120, dtype=torch.bfloat16)
    hidden[..., :2] = 1
    with bridge.first_head_logits(model.lm_head, 0, 1) as before:
        model.lm_head(hidden)
    control.fp32()
    with bridge.first_head_logits(model.lm_head, 0, 1) as after:
        model.lm_head(hidden)
    control.restore()
    assert before["target_first_tokens_tied"] is True
    assert before["global_argmax_token_id"] == 0
    assert before["global_argmax_tie_count"] == 2
    assert after["target_first_tokens_tied"] is False
    assert after["global_argmax_token_id"] == 1
    assert after["lure_minus_correct_first_logit"] == 0.00390625


def test_cpu_36_ledger_same_physical_edit_head_only_and_restore(configured_run, tmp_path):
    path, model, config, asset, anchors = configured_run
    result = bridge.run(path, tmp_path / "output")
    rows = json.loads((result / "response_ledger.json").read_bytes())
    summary = json.loads((result / "summary.json").read_bytes())
    captured = torch.load(result / "captured_states.pt", weights_only=True)
    applied = torch.load(result / "applied_states.pt", weights_only=True)
    assert len(rows) == 36
    assert len(json.loads((result / "baselines.json").read_bytes())) == 12
    assert len(json.loads((result / "responses.json").read_bytes())) == 24
    assert summary["precision_causal_gate"] is True
    assert summary["restored_weight_identity_passed"] is True
    assert summary["restored_raw_and_first_logits_passed"] is True
    assert summary["applied_state_identity_passed"] is True
    assert all(r["source_h0_bit_exact"] for r in rows)
    assert all(torch.equal(s, anchors["states"][key.split(":", 1)[1].rsplit(":", 1)[0]])
               for key, s in captured.items())
    trap = [r for r in rows if r["case_id"] == bridge.TRAP_ID and r["arm"] == "fixed_alpha1"]
    assert [r["raw_text"] for r in trap] == ["0<|im_end|>", "50<|im_end|>", "0<|im_end|>"]
    assert len({r["replacement_sha256"] for r in trap}) == 1
    for row in rows:
        key = f"{row['phase']}:{row['case_id']}:{row['arm']}"
        cid = row["case_id"]
        expected = ((anchors["states"][cid].float() + anchors["deltas"][cid]).to(
            torch.bfloat16) if row["arm"] == "fixed_alpha1" else anchors["states"][cid])
        assert applied[key].dtype == torch.bfloat16 and torch.equal(applied[key], expected)
        actual_delta = applied[key].float() - captured[key].float()
        assert row["observed_post_sha256"] == bridge.tensor_digest(applied[key])
        assert row["observed_actual_delta_sha256"] == bridge.tensor_digest(actual_delta)
        assert row["observed_edit_l2"] == float(actual_delta.norm())
        assert row["applied_prefill_capture_count"] == 1
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert not model.lm_head._forward_pre_hooks


def test_actual_post_observer_follows_edit_once_and_never_changes_decode():
    model = ToyModel()
    block = model.model.language_model.layers[55]
    source = torch.zeros(1, 2, 5120, dtype=torch.bfloat16)
    replacement = torch.ones(5120, dtype=torch.bfloat16)
    with bridge.prefill_state_hook(model, [55], prompt_length=2,
                                  replacements={55: replacement}) as before:
        with bridge.observe_applied_prefill(model, prompt_length=2) as after:
            output = block(source)
            decode = torch.full((1, 1, 5120), 2, dtype=torch.bfloat16)
            assert torch.equal(block(decode), decode)
    assert torch.equal(before.vectors[55], source[0, -1])
    assert torch.equal(after["state"], replacement)
    assert before.calls[55] == after["calls"] == 1
    assert torch.equal(output[0, 0], source[0, 0])
    assert torch.equal(output[0, -1], replacement)
    assert not block._forward_hooks


def test_post_hook_state_poisoning_retained_without_precision_promotion(
        configured_run, tmp_path, monkeypatch):
    path, model, config, asset, anchors = configured_run
    observer = bridge.observe_applied_prefill

    @contextmanager
    def corrupted_observer(model, *, prompt_length):
        def corrupt(_module, _args, output):
            poisoned = output.clone()
            poisoned[0, -1, 3] += 1
            return poisoned

        handle = model.model.language_model.layers[55].register_forward_hook(corrupt)
        try:
            with observer(model, prompt_length=prompt_length) as observed:
                yield observed
        finally:
            handle.remove()

    monkeypatch.setattr(bridge, "observe_applied_prefill", corrupted_observer)
    result = bridge.run(path, tmp_path / "output")
    rows = json.loads((result / "response_ledger.json").read_bytes())
    summary = json.loads((result / "summary.json").read_bytes())
    captured = torch.load(result / "captured_states.pt", weights_only=True)
    applied = torch.load(result / "applied_states.pt", weights_only=True)
    assert len(rows) == 1
    assert rows[0]["source_h0_bit_exact"] is True
    assert rows[0]["applied_state_bit_exact"] is False
    assert rows[0]["edit_l2"] == 0.0 and rows[0]["observed_edit_l2"] == 1.0
    assert not torch.equal(next(iter(captured.values())), next(iter(applied.values())))
    assert summary["technical_completed"] is False
    assert summary["applied_state_identity_passed"] is False
    assert summary["precision_causal_gate"] is False
    assert len(json.loads((result / "attempt_ledger.json").read_bytes())) == 36


def test_source_h0_mismatch_kept_and_stops_without_promotion(configured_run, tmp_path):
    path, model, config, asset, anchors = configured_run
    model.bridge_states = copy.deepcopy(model.bridge_states)
    model.bridge_states[bridge.TRAP_ID][3] = 1
    result = bridge.run(path, tmp_path / "output")
    summary = json.loads((result / "summary.json").read_bytes())
    rows = json.loads((result / "response_ledger.json").read_bytes())
    assert len(rows) == 1 and rows[0]["source_h0_bit_exact"] is False
    assert summary["precision_causal_gate"] is False
    assert summary["technical_completed"] is False
    assert summary["completed_free_generation_attempts"] == 1
    assert len(json.loads((result / "attempt_ledger.json").read_bytes())) == 36
    assert model.lm_head.weight.dtype == torch.bfloat16


def test_first_BF16_nonreplication_never_precision_claim(configured_run, tmp_path, monkeypatch):
    path, model, config, asset, anchors = configured_run
    original = bridge.generate_qwen_text_response

    def changed(*args, **kwargs):
        response = original(*args, **kwargs)
        if response.case_id == bridge.TRAP_ID:
            from dataclasses import replace

            response = replace(response, raw_text="50<|im_end|>", answer="50")
        return response

    monkeypatch.setattr(bridge, "generate_qwen_text_response", changed)
    result = bridge.run(path, tmp_path / "output")
    summary = json.loads((result / "summary.json").read_bytes())
    assert summary["technical_completed"] is True
    assert summary["first_bf16_source_replication_passed"] is False
    assert summary["precision_causal_gate"] is False
    assert summary["completed_free_generation_attempts"] == 36


def test_truncated_output_kept_not_completed_correct(configured_run, tmp_path, monkeypatch):
    path, model, config, asset, anchors = configured_run
    original = bridge.generate_qwen_text_response

    def truncated(*args, **kwargs):
        from dataclasses import replace

        return replace(original(*args, **kwargs), hit_max_tokens=True, output_tokens=64)

    monkeypatch.setattr(bridge, "generate_qwen_text_response", truncated)
    result = bridge.run(path, tmp_path / "output")
    summary = json.loads((result / "summary.json").read_bytes())
    assert summary["truncated"] == 36
    assert summary["complete_valid_output_gate"] is False
    assert summary["precision_causal_gate"] is False


def test_anchor_checksum_refused_before_model(configured_run, tmp_path, monkeypatch):
    path, model, config, asset, anchors = configured_run
    config["precision_bridge"]["anchor_sha256"] = "0" * 64
    path.write_text(render_toml(config), encoding="utf8")
    monkeypatch.setattr(bridge, "load_qwen_text_generation_model",
                        lambda *a, **k: pytest.fail("Model must not load after checksum failure"))
    with pytest.raises(ValueError, match="checksum"):
        bridge.run(path, tmp_path / "output")

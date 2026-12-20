"""CPU-only actual-hook regressions for separate own-layer causal drivers."""

from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import targeted_type_bank_layer_causal as science


class Add(torch.nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.amount = amount

    def forward(self, value):
        return value + self.amount


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [Add({47: 0.125, 55: 0.25, 63: 0.5}.get(i, 0.0)) for i in range(64)]
        )
        self.embedding = torch.nn.Embedding(100, 5120, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(5120, 100, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[0, 0] = -1
            self.lm_head.weight[1, 0] = 1
        self.generation_config = SimpleNamespace(eos_token_id=99)
        self.actual_generation_calls = 0
        self.eval().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head

    def generate(self, **kwargs):
        assert kwargs["use_cache"] is True
        assert kwargs["do_sample"] is False
        assert kwargs["num_beams"] == 1
        assert kwargs["max_new_tokens"] == 64
        self.actual_generation_calls += 1
        ids = kwargs["input_ids"]
        hidden = torch.ones((1, ids.shape[1], 5120), dtype=torch.bfloat16)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        answer = int(self.lm_head(hidden)[0, -1].argmax())
        return torch.cat([ids, torch.tensor([[answer, 99]])], dim=1)


class Processor:
    pad_token_id = 99
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": torch.tensor([[10, 11, 12]])}

    def encode(self, text, **kwargs):
        return [int(text)]

    def decode(self, ids, **kwargs):
        return str(ids[0]) + "<|im_end|>"


def case():
    return {"case_id": "toy", "pair_id": science.PAIR_ID, "primary_type": "premise",
            "condition": "trap", "split": "discovery", "semantic_group": "one_family",
            "prompt": "Toy only\nAnswer:", "correct_answer": "1", "lure_answer": "0"}


@pytest.mark.parametrize("layer,expected", [(47, 1.125), (55, 1.375), (63, 1.875)])
def test_actual_before_after_observer_uses_requested_block_not_l55(layer, expected):
    model, processor = Model(), Processor()
    initial_hooks = science.base.hook_inventory(model)
    row, captured = science.generate_native(model, processor, case(), layer=layer, arm="baseline")
    assert captured["h0"][0].item() == expected
    assert torch.equal(captured["h0"], captured["actual"])
    assert row["layer_zero_based"] == layer
    assert row["module_path"].endswith(f"layers.{layer}")
    assert row["generation_calls"] == 1
    identity, same = science.generate_native(
        model, processor, case(), layer=layer, arm="identity", replacement=captured["h0"],
    )
    assert identity["raw_text"] == row["raw_text"]
    assert torch.equal(same["head_input"], captured["head_input"])
    replacement = torch.full((5120,), -4.0, dtype=torch.bfloat16)
    edited, actual = science.generate_native(
        model, processor, case(), layer=layer, arm="K24", replacement=replacement,
    )
    assert torch.equal(actual["actual"], replacement)
    assert torch.equal(actual["h0"], captured["h0"])
    assert edited["raw_text"] != row["raw_text"]
    assert edited["actual_edit_l2"] > 0
    assert model.actual_generation_calls == 3
    assert science.base.hook_inventory(model) == initial_hooks


@pytest.mark.parametrize("layer", [True, 47.0, "47", 46, 64, None])
def test_invalid_layer_fails_before_generation(layer):
    model = Model()
    with pytest.raises(ValueError):
        science.generate_native(model, Processor(), case(), layer=layer, arm="baseline")
    assert model.actual_generation_calls == 0


def test_wrong_layer_never_fires_and_observer_is_removed():
    model = Model()
    initial = science.base.hook_inventory(model)
    with pytest.raises(ValueError, match="did_not_fire"):
        with science.observe_own_applied_prefill(model, layer=47, prompt_length=3):
            model.model.language_model.layers[55](torch.ones(1, 3, 5120, dtype=torch.bfloat16))
    assert science.base.hook_inventory(model) == initial


def test_observer_cleanup_after_exception():
    model = Model()
    initial = science.base.hook_inventory(model)
    with pytest.raises(RuntimeError, match="toy"):
        with science.observe_own_applied_prefill(model, layer=63, prompt_length=3):
            raise RuntimeError("toy")
    assert science.base.hook_inventory(model) == initial


def test_four_input_matrix_keeps_actual_rd_slots_and_short_bank_alias():
    cases = [{"case_id": str(i)} for i in range(4)]
    banks = [{"feature_ids": [1], "requested_widths": [8], "bank_id": "small"},
             {"feature_ids": [1, 2], "requested_widths": [24], "bank_id": "large"}]
    assert len(science.base.planned_attempts(cases, banks)) == 28
    alias = [{"feature_ids": [1], "requested_widths": [8, 24], "bank_id": "both"}]
    assert len(science.base.planned_attempts(cases, alias)) == 24


@pytest.mark.parametrize("gate", ["causal_protocol_gate", "technical_completed"])
def test_done_marker_requires_complete_actual_gate(gate, capsys):
    summary = {"technical_completed": True, "causal_protocol_gate": True,
               "layer_zero_based": 47, "n_generated_conditions": 28,
               "n_planned_conditions": 28, "n_unavailable_conditions": 0}
    summary[gate] = False
    with pytest.raises(ValueError, match="before_DONE"):
        science.emit_verified_done("path", summary)
    assert "DONE" not in capsys.readouterr().out


def test_done_marker_after_complete_protocol_has_transport_contract(capsys):
    summary = {"technical_completed": True, "causal_protocol_gate": True,
               "layer_zero_based": 63, "n_generated_conditions": 27,
               "n_planned_conditions": 28, "n_unavailable_conditions": 1}
    assert science.emit_verified_done("path", summary) == "path"
    assert capsys.readouterr().out.startswith("DONE own-layer native causal L63: 27/28")

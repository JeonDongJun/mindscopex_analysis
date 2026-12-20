"""CPU toy model: actual native generate hooks, no downloaded model or GPU."""

import copy
import types

import pytest
import torch

from experiments.jobs import greedy_structural_numeric_screen_27b as probe
from experiments.jobs import greedy_structural_numeric_screen_v2 as science


def test_launcher_registers_27b_screen_with_completed_summary_and_full_collection():
    from experiments.runners.launch_colab import (
        FULL_ARCHIVE_REQUIRED_JOBS,
        JOB_PATHS,
        SUMMARY_REQUIRED_JOBS,
    )

    assert JOB_PATHS[probe.JOB] == "experiments/jobs/greedy_structural_numeric_screen_27b.py"
    assert probe.JOB in SUMMARY_REQUIRED_JOBS
    assert probe.JOB in FULL_ARCHIVE_REQUIRED_JOBS


class Processor:
    pad_token_id = 7
    eos_token_id = 7

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs.copy()))
        return {"input_ids": torch.tensor([[1, 2, 9 if kwargs["enable_thinking"] else 3]])}

    def decode(self, ids, **kwargs):
        return ("calculation</think>\n" if 8 in list(ids) else "") + "2<|im_end|>"

    def encode(self, text, **kwargs):
        return [4 if text == "2" else 5]


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 5120, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(5120, 16, bias=False, dtype=torch.bfloat16)
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(64)]
        )
        self.generation_config = types.SimpleNamespace(eos_token_id=7)
        self.config = types.SimpleNamespace(_commit_hash=None)
        self.generate_calls = 0
        with torch.no_grad():
            self.embed.weight.fill_(1)
            self.lm_head.weight.zero_()

    def get_input_embeddings(self):
        return self.embed

    def forward(self, *args, **kwargs):
        raise AssertionError("No additional standalone model forward allowed")

    def generate(self, *, input_ids, **kwargs):
        self.generate_calls += 1
        hidden = self.embed(input_ids)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        self.lm_head(hidden)
        suffix = [8, 4, 7] if int(input_ids[0, -1]) == 9 else [4, 7]
        return torch.cat([input_ids, torch.tensor([suffix])], dim=1)


def case():
    return {
        "case_id": "cpu_example",
        "primary_type": "relation",
        "prompt": "A numeric question",
        "correct_answer": "2",
        "lure_answer": "1",
    }


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Toy().eval()
    model.requires_grad_(False)
    return model, Processor()


def test_scientific_asset_and_split_exactly_reused():
    assert probe.asset_bytes() == science.asset_bytes()
    assert probe.chunk_cases is science.chunk_cases
    assert probe.MAIN_SYSTEM == science.MAIN_SYSTEM == probe.SYSTEM
    assert probe.LAYERS == (47, 55, 63) and probe.WIDTH == 5120
    for chunk in (1, 2, 3):
        cases = probe.chunk_cases(probe.dataset(), chunk)
        assert len(cases) == 32
        assert all(c["prompt"] == c["question"] + probe.RUNTIME_SUFFIX for c in cases)


def test_actual_OFF_generate_once_captures_three_layers_and_EOS(cpu):
    model, processor = cpu
    row, states = probe.generate_case(model, processor, case(), False)
    assert model.generate_calls == 1 and "generate" not in model.__dict__
    assert set(states) == {47, 55, 63}
    assert all(s.dtype == torch.bfloat16 and s.shape == (5120,) for s in states.values())
    assert row["model_id"] == "Qwen/Qwen3.5-27B"
    assert row["generated_token_ids"] == [4, 7] and row["ended_with_eos"] is True
    assert row["behavior_label"] == "correct" and row["valid_complete_answer"] is True
    assert (
        row["reasoning_tokens"] == 0 and row["effective_generation_policy"]["max_new_tokens"] == 64
    )
    assert row["legacy_textual_thinking_fallback_used"] is False
    assert len(processor.calls) == 2  # Tokenization is not an additional model forward.


def test_actual_ON_generate_once_without_state_capture(cpu):
    model, processor = cpu
    row, states = probe.generate_case(model, processor, case(), True)
    assert model.generate_calls == 1 and states == {}
    assert row["thinking_protocol_ok"] is True and row["behavior_label"] == "correct"
    assert (
        row["captured_layers"] == []
        and row["effective_generation_policy"]["max_new_tokens"] == 4096
    )
    assert row["prompt_token_ids"][-1] == 9


def test_own_h0_identity_replacement_matches_actual_post(cpu):
    model, processor = cpu
    baseline, states = probe.generate_case(model, processor, case(), False)
    identity, next_states = probe.generate_case(
        model, processor, case(), False, replacement=states[55]
    )
    assert identity["raw_text"] == baseline["raw_text"]
    assert identity["generated_token_ids"] == baseline["generated_token_ids"]
    assert identity["applied_l55_sha256"] == baseline["applied_l55_sha256"]
    assert all(torch.equal(states[layer], next_states[layer]) for layer in probe.LAYERS)
    assert model.generate_calls == 2
    assert probe.own_identity_matches(baseline, identity, states, next_states) is True


@pytest.mark.parametrize("field", ["generated_token_ids", "eos_token_ids", "raw_text"])
def test_identity_requires_actual_ids_and_EOS_not_only_same_decoded_numeric_answer(cpu, field):
    model, processor = cpu
    baseline, states = probe.generate_case(model, processor, case(), False)
    identity = copy.deepcopy(baseline)
    identity[field] = "changed" if field == "raw_text" else [99, 7]
    assert probe.own_identity_matches(baseline, identity, states, states) is False


def test_observer_restores_instance_generate_after_failure(cpu):
    model, _ = cpu
    original = model.generate
    with pytest.raises(ValueError):
        with probe.observe_generate(model, [1, 2, 3], False):
            model.generate(
                input_ids=torch.tensor([[99]]),
                do_sample=False,
                num_beams=1,
                max_new_tokens=64,
                use_cache=True,
            )
    assert "generate" not in model.__dict__ and model.generate == original
    assert model.generate_calls == 0


def test_observer_restores_preexisting_instance_override(cpu):
    model, _ = cpu
    old = model.generate
    model.generate = old
    with pytest.raises(RuntimeError):
        with probe.observe_generate(model, [1, 2, 3], False):
            raise RuntimeError("CPU intentional stop")
    assert model.__dict__["generate"] is old


@pytest.mark.parametrize("mode", [0, 1, None, "OFF"])
def test_nonboolean_modes_rejected_before_generation(cpu, mode):
    model, processor = cpu
    with pytest.raises(ValueError):
        probe.generate_case(model, processor, case(), mode)
    assert model.generate_calls == 0


@pytest.mark.parametrize("field", ["head_weight_sha256", "non_head_weights_sha256", "head_dtype"])
def test_named_parameter_mismatch_fails_before_any_generation(cpu, field):
    model, _ = cpu
    expected = probe.PrecisionController(model).original
    expected[field] = "wrong"
    with pytest.raises(ValueError, match="named_BF16_head"):
        probe.source_parameter_proof(model, expected)
    assert model.generate_calls == 0


def test_named_parameter_proof_preserves_unknown_commit_not_fabrication(cpu):
    model, _ = cpu
    expected = probe.PrecisionController(model).original
    _, proof = probe.source_parameter_proof(model, expected)
    assert proof["source_checkpoint_parameter_continuity_established"] is True
    assert proof["raw_config_commit_hash"] is None
    assert proof["HF_metadata_alone_used_as_weight_proof"] is False
    assert proof["SAE_loaded"] is False and proof["all_parameters_frozen"] is True


@pytest.mark.parametrize("mutation", ["dtype", "shape", "nonfinite"])
def test_wrong_actual_capture_shape_dtype_finite_rejected(mutation):
    value = torch.ones(5120, dtype=torch.bfloat16)
    if mutation == "dtype":
        value = value.float()
    elif mutation == "shape":
        value = value[:4096]
    else:
        value[0] = float("nan")
    assert probe.state_ok(value) is False


def test_behavior_summary_counts_same_scientific_definitions_except_model_role():
    cases = science.chunk_cases(science.dataset(), 1)
    rows = [
        {
            **c,
            "enable_thinking": mode,
            "behavior_label": "correct",
            "hit_max_tokens": False,
            "valid_complete_answer": True,
        }
        for c in cases
        for mode in (False, True)
    ]
    old, new = (
        science.summary(rows, cases, complete=True),
        probe.behavior_summary(rows, cases, complete=True),
    )
    assert new["job"] == probe.JOB and new["evaluation_role"] == probe.ROLE
    for key in (
        "groups",
        "paired_behavior",
        "n_cases",
        "n_baselines",
        "truncated",
        "invalid_numeric",
        "split_recipe",
    ):
        assert new[key] == old[key]

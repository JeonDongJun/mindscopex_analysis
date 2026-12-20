"""CPU-only tests: no model downloads, external APIs, queue writes or real GPU calls."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import greedy_prompt_budget_cross as diagnostic


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize("body", ["Price?", "A sentence says Give one number only. internally?"])
def test_only_exact_terminal_markers_removed(body):
    prompt = body + diagnostic.SUFFIX + diagnostic.ANSWER_MARKER
    assert diagnostic.split_exact_source_prompt(prompt, has_numeric_instruction=True) == body
    assert diagnostic.prompt_surface(body, True, True) == prompt


@pytest.mark.parametrize("prompt", ["Question?", "Question?\nAnswer: ", "Question?\nanswer:"])
def test_malformed_answer_marker_rejected(prompt):
    with pytest.raises(ValueError, match="answer_marker"):
        diagnostic.split_exact_source_prompt(prompt, has_numeric_instruction=True)


@pytest.mark.parametrize(
    "prompt", ["Question?\nAnswer:", "Question? Give one number only!\nAnswer:"]
)
def test_missing_exact_numeric_suffix_rejected(prompt):
    with pytest.raises(ValueError, match="numeric_instruction"):
        diagnostic.split_exact_source_prompt(prompt, has_numeric_instruction=True)


def test_arithmetic_content_unmodified_and_source_marker_retained():
    body = "What is 7 minus 7?"
    assert (
        diagnostic.split_exact_source_prompt(body + "\nAnswer:", has_numeric_instruction=False)
        == body
    )
    assert diagnostic.prompt_surface(body, False, True) == body + "\nAnswer:"
    with pytest.raises(ValueError, match="Arithmetic"):
        diagnostic.split_exact_source_prompt(
            body + diagnostic.SUFFIX + "\nAnswer:", has_numeric_instruction=False
        )


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_prompt_factors_are_typed_booleans(value):
    with pytest.raises(ValueError, match="booleans"):
        diagnostic.prompt_surface("Q?", value, True)


@pytest.mark.parametrize("budget", [True, 64.0, "64", 128, 8192, None])
def test_budget_strict_and_prespecified(budget):
    with pytest.raises(ValueError, match="budget"):
        diagnostic.generation_policy(budget)


def test_processor_identity_first_only_does_not_retain_all_steps():
    processor = diagnostic.FirstStepScoreCapture()
    first, later = torch.tensor([[1.0, 4.0, -float("inf")]]), torch.tensor([[8.0, 2.0, 1.0]])
    ids = torch.tensor([[4, 5]])
    assert processor(ids, first) is first
    first[0, 0] = 999
    assert processor(torch.tensor([[4, 5, 1]]), later) is later
    assert processor.scores.tolist() == [1.0, 4.0, -float("inf")]
    assert processor.input_ids == [4, 5]
    assert processor.calls == 2


@pytest.mark.parametrize("shape", [(4,), (2, 4), (1, 2, 4)])
def test_processor_wrong_shape_rejected(shape):
    with pytest.raises(ValueError, match="shape"):
        diagnostic.FirstStepScoreCapture()(torch.tensor([[1]]), torch.zeros(shape))


class ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 3

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join({1: "10", 2: "5", 3: "<|im_end|>"}[value] for value in ids)


class ToyModel(torch.nn.Module):
    def __init__(self, *, fail=False, truncate=False):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        self.head = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[1, 0] = 9
        self.generation_config = SimpleNamespace(
            eos_token_id=[3], renormalize_logits=False, watermarking_config=None
        )
        self.fail, self.truncate = fail, truncate
        self.last_kwargs = None

    def get_output_embeddings(self):
        return self.head

    def generate(self, *, input_ids, attention_mask, **kwargs):
        self.last_kwargs = kwargs
        assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
        assert kwargs["use_cache"] is True
        assert "output_scores" not in kwargs
        hidden = torch.ones((1, input_ids.shape[-1], 4), dtype=torch.bfloat16)
        for layer in self.layers:
            hidden = layer(hidden)
        logits = self.head(hidden)
        if self.fail:
            raise RuntimeError("synthetic failure")
        processed = logits[:, -1].float().clone()
        # Simulate a built-in processor: raw head argmax=1; final scores argmax=2.
        processed[:, 2] = 20
        for processor in kwargs["logits_processor"]:
            processor(input_ids, processed)
        if self.truncate:
            generated = [2] * kwargs["max_new_tokens"]
            for step in range(1, len(generated)):
                for processor in kwargs["logits_processor"]:
                    processor(torch.cat((input_ids, torch.tensor([[2] * step])), -1), processed)
        else:
            generated = [int(processed.argmax()), 3]
            self.head(torch.ones((1, 1, 4), dtype=torch.bfloat16))
            for processor in kwargs["logits_processor"]:
                processor(torch.cat((input_ids, torch.tensor([[2]])), -1), processed)
        return torch.cat((input_ids, torch.tensor([generated])), dim=-1)


def condition(budget=64):
    return {
        "case_id": "price::number1_answer1::budget" + str(budget),
        "base_case_id": "price",
        "prompt_variant_id": "price::number1_answer1",
        "primary_type": "relation",
        "prompt": "Price? Give one number only.\nAnswer:",
        "correct_answer": "5",
        "lure_answer": "10",
        "condition": "trap",
        "semantic_group": "price_family",
        "source_split": "heldout",
        "evaluation_role": diagnostic.ROLE,
        "known_development": True,
        "numeric_instruction": True,
        "answer_marker": True,
        "max_new_tokens": budget,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
    }


def toy_generate(monkeypatch, model, budget=64):
    monkeypatch.setattr(
        diagnostic,
        "prepare_qwen_inputs",
        lambda *a, **kw: {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        },
    )
    return diagnostic.generate_condition(
        model,
        ToyTokenizer(),
        condition(budget),
        layers=(0, 1),
        block_path="layers.{layer}",
        expected_width=4,
    )


def test_actual_token_raw_head_and_processed_scores_are_separate(monkeypatch):
    model = ToyModel()
    row, capture = toy_generate(monkeypatch, model)
    assert row["raw_head_argmax_token_id"] == 1
    assert row["processed_scores_argmax_token_id"] == 2
    assert row["actual_first_generated_token_id"] == row["generated_token_ids"][0] == 2
    assert row["raw_argmax_matches_actual_first"] is False
    assert row["processed_argmax_matches_actual_first"] is True
    assert row["answer_label"] == "correct" and row["valid_complete_answer"] is True
    assert row["generated_token_ids"] == [2, 3] and row["ended_with_eos"] is True
    assert row["head_calls"] == row["score_processor_calls"] == row["output_tokens"] == 2
    assert capture["raw_head_logits"].dtype == torch.bfloat16
    assert capture["processed_generation_scores"].dtype == torch.float32
    assert set(capture["states"]) == {0, 1}
    assert all(not module._forward_hooks for module in [*model.layers, model.head])


def test_actual_budget_passed_without_changing_model_policy(monkeypatch):
    model = ToyModel()
    first, _ = toy_generate(monkeypatch, model, 64)
    second, _ = toy_generate(monkeypatch, model, 4096)
    assert model.last_kwargs["max_new_tokens"] == 4096
    assert first["effective_generation_policy"]["max_new_tokens"] == 64
    assert second["effective_generation_policy"]["max_new_tokens"] == 4096
    assert first["raw_text"] == second["raw_text"]
    assert first["generated_token_ids"] == second["generated_token_ids"]


def test_true_length_limit_not_eos_is_truncated(monkeypatch):
    row, _ = toy_generate(monkeypatch, ToyModel(truncate=True), 64)
    assert row["output_tokens"] == 64 and row["ended_with_eos"] is False
    assert row["hit_max_tokens"] is True and row["answer_label"] == "truncated"
    assert row["valid_complete_answer"] is False


def test_generation_exception_removes_all_hooks(monkeypatch):
    model = ToyModel(fail=True)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        toy_generate(monkeypatch, model)
    assert all(not module._forward_hooks for module in [*model.layers, model.head])


@pytest.mark.parametrize(
    "key,value",
    [
        ("renormalize_logits", True),
        ("renormalize_logits", 0),
        ("watermarking_config", {}),
        ("watermarking_config", "configured"),
    ],
)
def test_post_custom_processors_checked_without_changing_settings(monkeypatch, key, value):
    model = ToyModel()
    setattr(model.generation_config, key, value)
    with pytest.raises(ValueError, match="processor_not_proven"):
        toy_generate(monkeypatch, model)
    assert getattr(model.generation_config, key) == value
    assert model.last_kwargs is None  # refused before generating


@pytest.mark.parametrize("key", ["renormalize_logits", "watermarking_config"])
def test_unknown_post_custom_processor_metadata_refused(key):
    model = ToyModel()
    delattr(model.generation_config, key)
    with pytest.raises(ValueError, match="processor_not_proven"):
        diagnostic.processor_tail_guard(model)


@pytest.mark.parametrize("value", [True, [True], (3,), [3, 3], [-1], "3"])
def test_generation_eos_type_and_duplicates_rejected(value):
    with pytest.raises(ValueError, match="EOS"):
        diagnostic.normalized_eos(value)


def comparison_fixture():
    rows, captures = [], {}
    for budget in (64, 4096):
        row = {
            **condition(budget),
            "prompt_token_ids": [1, 2],
            "generated_token_ids": [2, 3],
            "raw_text": "5<|im_end|>",
            "answer_label": "correct",
            "hit_max_tokens": False,
            "valid_complete_answer": True,
        }
        rows.append(row)
        captures[row["case_id"]] = {
            "states": {layer: torch.ones(4, dtype=torch.bfloat16) for layer in diagnostic.LAYERS},
            "raw_head_logits": torch.tensor([1, 3, 2], dtype=torch.bfloat16),
            "processed_generation_scores": torch.tensor([1, 3, -float("inf")]),
        }
    return rows, captures


def test_exact_prefill_and_raw_text_are_independent_fields():
    rows, captures = comparison_fixture()
    rows[1]["raw_text"] = "5.0<|im_end|>"
    result = diagnostic.compare_budgets(rows, captures)[0]
    assert result["four_layer_h0_exact"] is True and result["raw_head_logits_exact"] is True
    assert result["raw_output_equal"] is False and result["scoring_label_equal"] is True


def test_prefill_mismatch_is_typed_false_not_invented_equivalence():
    rows, captures = comparison_fixture()
    captures[rows[1]["case_id"]]["states"][15][0] += 1
    captures[rows[1]["case_id"]]["raw_head_logits"][0] += 1
    result = diagnostic.compare_budgets(rows, captures)[0]
    assert result["four_layer_h0_exact"] is False and result["raw_head_logits_exact"] is False
    summary = diagnostic.descriptive_summary(rows, [result], complete=True)
    assert summary["prefill_equivalence_passed"] is False
    assert (
        summary["feature_selection_allowed"] is False and summary["optimal_prompt_claim"] is False
    )


def test_partial_does_not_invent_missing_budget_and_preserves_denominator():
    rows, captures = comparison_fixture()
    assert diagnostic.compare_budgets(rows[:1], captures) == []
    rows[0].update(hit_max_tokens=True, answer_label="truncated", valid_complete_answer=False)
    rows[1].update(answer_label="invalid", valid_complete_answer=False)
    summary = diagnostic.descriptive_summary(rows, [], complete=False)
    assert summary["n_baselines"] == 2
    assert summary["truncated"] == summary["invalid"] == 1
    assert summary["status"] == "partial_diagnostic"
    assert summary["prefill_equivalence_passed"] is False
    assert summary["automatic_sae_discovery_gate_allowed"] is False


def test_duplicate_budget_condition_rejected():
    rows, captures = comparison_fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        diagnostic.compare_budgets([rows[0], copy.deepcopy(rows[0])], captures)


def valid_config():
    return {
        "run": {"name": diagnostic.NAME, "job": "greedy_prompt_budget_cross"},
        "model": {
            "id": diagnostic.MODEL,
            "revision": diagnostic.MODEL_REVISION,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "block_path_template": diagnostic.BLOCK_PATH,
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "enable_thinking": False,
            "use_cache": True,
            "system_prompt": diagnostic.SYSTEM,
            "budgets": [64, 4096],
        },
        "probe": {
            "case_selection_path": diagnostic.INVENTORY_PATH,
            "evaluation_role": diagnostic.ROLE,
        },
        "diagnostic": {
            "feature_selection_allowed": False,
            "automatic_sae_discovery_gate_allowed": False,
        },
    }


def test_fixed_configuration_accepted():
    diagnostic.validate_config(valid_config())


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model", "revision", "latest"),
        ("model", "dtype", "float32"),
        ("generation", "do_sample", True),
        ("generation", "num_beams", True),
        ("generation", "seeds", [42, 43]),
        ("generation", "seeds", [42.0]),
        ("generation", "budgets", [64, 8192]),
        ("generation", "budgets", [64.0, 4096]),
        ("generation", "enable_thinking", True),
        ("generation", "system_prompt", "Other system"),
        ("diagnostic", "feature_selection_allowed", True),
        ("diagnostic", "automatic_sae_discovery_gate_allowed", 0),
    ],
)
def test_unapproved_configuration_mutation_rejected(section, key, value):
    config = valid_config()
    config[section][key] = value
    with pytest.raises(ValueError, match="protocol"):
        diagnostic.validate_config(config)


def test_sae_configuration_explicitly_forbidden():
    config = valid_config()
    config["sae"] = {"feature_bank_path": "27B_bank.json"}
    with pytest.raises(ValueError, match="protocol"):
        diagnostic.validate_config(config)

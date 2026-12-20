"""Offline toy-model checks; these are not empirical Qwen/SAE pilot results."""

from __future__ import annotations

import copy
import json
from collections import UserDict
from types import SimpleNamespace

import pytest
import torch

from experiments.jobs import cognitive_traps_sae_pilot_20261102 as worker


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    all_special_ids = [0, 1, 2]
    special = {"<eos>": 0, "<think>": 1, "</think>": 2}
    chat_template = "toy-template"

    def __init__(self):
        self.modes = []

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, position = [], [], 0
        while position < len(text):
            found = next((key for key in self.special if text.startswith(key, position)), None)
            end = position + (len(found) if found else 1)
            ids.append(self.special[found] if found else ord(text[position]) + 10)
            offsets.append((position, end))
            position = end
        result = UserDict(input_ids=ids)
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        self.modes.append(enable_thinking)
        text = "\n".join(message["content"] for message in messages)
        text += "\nassistant:<think>" if enable_thinking else "\nassistant:<think></think>"
        return self(text)["input_ids"] if tokenize else text

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        inverse = {value: key for key, value in self.special.items()}
        return "".join(
            ("" if skip_special_tokens else inverse[value]) if value in inverse else chr(value - 10)
            for value in ids
        )


class ToyBlock(torch.nn.Module):
    def __init__(self, amount, tuple_output=False):
        super().__init__()
        self.amount = amount
        self.tuple_output = tuple_output

    def forward(self, hidden):
        hidden = hidden + self.amount
        return (hidden,) if self.tuple_output else hidden


class ToyModel(torch.nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.ones(1))
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            [ToyBlock(1, tuple_output=True), ToyBlock(2)]
        )
        self.tokenizer = tokenizer
        self.generation_config = SimpleNamespace(eos_token_id=0)
        self.seen_ids = []
        self.stop_ids = None

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep=0):
        self.seen_ids.append(input_ids.tolist())
        hidden = torch.stack((input_ids.float(), input_ids.float() * 2), dim=-1)
        for block in self.model.language_model.layers:
            hidden = worker.hidden_from_output(block(hidden))
        logits = hidden[..., :1].expand(-1, -1, 256)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits)

    def generate(
        self,
        input_ids,
        attention_mask,
        do_sample,
        max_new_tokens,
        use_cache,
        pad_token_id,
        eos_token_id,
    ):
        self.stop_ids = eos_token_id
        prompt = self.tokenizer.decode(input_ids[0].tolist())
        thinking = prompt.rfind("<think>") > prompt.rfind("</think>")
        text = "check</think>A<eos>" if thinking else "A<eos>"
        generated = self.tokenizer(text)["input_ids"][:max_new_tokens]
        suffix = torch.tensor([generated], device=input_ids.device)
        return torch.cat((input_ids, suffix), dim=1)


def case():
    return {
        "case_id": "toy",
        "family": "numeric",
        "condition": "trap",
        "scenario_id": "s1",
        "question": "There are two items.\nHow many items?",
        "atomic_facts": ["There are two items."],
        "decisive_evidence": {"query": "How many items?"},
        "options": {"A": "2", "B": "3", "C": "4", "D": "5"},
        "correct_answer": "A",
        "lure_answer": "B",
    }


def toy_sae():
    return {
        "W_enc": torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        "W_dec": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]]),
        "b_enc": torch.zeros(4),
        "b_dec": torch.tensor([100.0, 100.0]),
    }


def test_prompt_uses_actual_template_boolean_and_accepts_batch_encoding_mapping():
    tokenizer = CharacterTokenizer()
    off = worker.make_prompt(tokenizer, case(), False)
    on = worker.make_prompt(tokenizer, case(), True)
    assert tokenizer.modes == [False, False, True, True]
    assert not off["initial_thinking"] and on["initial_thinking"]
    assert off["input_ids"] != on["input_ids"]
    assert worker.as_ids(UserDict(input_ids=[1, 2])) == [1, 2]


def test_query_fallback_uses_actual_english_dataset_schema():
    tokenizer = CharacterTokenizer()
    prompt = worker.make_prompt(tokenizer, case(), False)
    spans = worker.semantic_prompt_spans(prompt["text"], case())
    query = [span for span in spans if span[2] == "prompt_query"]
    assert len(query) == 1
    assert prompt["text"][query[0][0] : query[0][1]] == "How many items?"


def test_tightened_prompts_are_native_aligned_and_do_not_leak_gold_metadata():
    tokenizer = CharacterTokenizer()
    altered = {
        **case(),
        "correct_answer": "D",
        "lure_answer": "C",
        "rationale": "PRIVATE_GOLD_MARKER",
        "oracle": {"private": "SECRET"},
    }
    assert worker.question_text(case()).endswith(worker.REPLY_INSTRUCTION)
    assert "Do not include any explanation in the final answer." in worker.SYSTEM
    for mode in (False, True):
        prompt = worker.make_prompt(tokenizer, case(), mode)
        changed = worker.make_prompt(tokenizer, altered, mode)
        assert prompt == changed
        assert prompt["input_ids"] == tokenizer(prompt["text"])["input_ids"]
        assert "PRIVATE_GOLD_MARKER" not in prompt["text"]
        assert "SECRET" not in prompt["text"]


def test_generation_uses_native_chat_and_model_eos_union(tmp_path):
    tokenizer = CharacterTokenizer()
    model = ToyModel(tokenizer)
    model.generation_config.eos_token_id = 9
    assert worker.generation_stop_ids(model, tokenizer) == [0, 9]
    worker.behavior({"modes": [False]}, [case()], model, tokenizer, tmp_path)
    row = worker.read_jsonl(tmp_path / "behavior.jsonl")[0]
    assert model.stop_ids == [0, 9]
    assert row["generation_stop_ids"] == [0, 9]
    assert row["tokenizer_eos_token_id"] == 0
    assert row["model_eos_token_id"] == 9
    assert row["eos_terminated"] and row["outcome"] == "correct"


def test_stop_union_ignores_invalid_ids_and_rejects_absent_stops():
    tokenizer = CharacterTokenizer()
    model = ToyModel(tokenizer)
    model.generation_config.eos_token_id = [None, -1, 9, "7", 9]
    assert worker.generation_stop_ids(model, tokenizer) == [0, 9]
    tokenizer.eos_token_id = None
    model.generation_config.eos_token_id = None
    with pytest.raises(ValueError, match="No valid"):
        worker.generation_stop_ids(model, tokenizer)


def test_visible_scoring_strips_chat_markers_but_preserves_think_boundaries():
    tokenizer = CharacterTokenizer()
    tokenizer.special = {**tokenizer.special, "<endchat>": 3}
    tokenizer.all_special_ids = [0, 1, 2, 3]
    raw = "<think>check</think>A<eos>\n<endchat>"
    ids = tokenizer(raw)["input_ids"]
    text, removed, preserved = worker.score_text_from_ids(tokenizer, ids)
    assert text == "<think>check</think>A\n"
    assert removed == [0, 3] and preserved == [1, 2]
    assert worker.visible_final(text)[0] == "A"
    row = {
        "prompt": worker.make_prompt(tokenizer, case(), False),
        "generated_ids": ids,
        "score_text": text,
        "outcome": "correct",
        "answer": "A",
    }
    tokens = worker.token_annotations(tokenizer, case(), row)
    assert len([token for token in tokens if token["is_final_label"]]) == 1


def test_behavior_keeps_special_think_delimiters_and_has_no_forced_close(tmp_path):
    tokenizer = CharacterTokenizer()
    model = ToyModel(tokenizer)
    config = {"modes": [False, True], "max_new_tokens_off": 64, "max_new_tokens_on": 1024}
    worker.behavior(config, [case()], model, tokenizer, tmp_path)
    rows = worker.read_jsonl(tmp_path / "behavior.jsonl")
    assert len(rows) == 2
    assert [row["outcome"] for row in rows] == ["correct", "correct"]
    assert rows[1]["score_text"] == "check</think>A"
    assert rows[1]["raw_completion"].endswith("A<eos>")
    assert rows[1]["generated_ids"][-1] == tokenizer.eos_token_id
    worker.behavior(config, [case()], model, tokenizer, tmp_path)
    assert len(worker.read_jsonl(tmp_path / "behavior.jsonl")) == 2


@pytest.mark.parametrize(
    "text,initial,expected",
    [
        ("A", False, "A"),
        ("check</think>A", True, "A"),
        ("<think>B</think>Answer: A", False, "A"),
        ("A or B", False, None),
        ("Answer: A\nAnswer: B", False, None),
        ("unfinished", True, None),
    ],
)
def test_visible_final_strict_format_and_thinking_state(text, initial, expected):
    assert worker.visible_final(text, initial)[0] == expected


def test_truncation_and_errors_do_not_become_lure():
    assert (
        worker.score_completion(case(), "B", initial_thinking=False, truncated=True)[0]
        == "truncated"
    )
    assert (
        worker.score_completion(case(), "B", initial_thinking=False, truncated=False, error=True)[0]
        == "error"
    )
    assert (
        worker.score_completion(case(), "B", initial_thinking=False, truncated=False)[0] == "lure"
    )


def test_token_alignment_includes_reasoning_final_and_prediction_position(tmp_path):
    tokenizer = CharacterTokenizer()
    worker.behavior({"modes": [True]}, [case()], ToyModel(tokenizer), tokenizer, tmp_path)
    row = worker.read_jsonl(tmp_path / "behavior.jsonl")[0]
    tokens = worker.token_annotations(tokenizer, case(), row)
    assert any("prompt_query" in token["regions"] for token in tokens)
    assert any("generation_reasoning" in token["regions"] for token in tokens)
    final = next(token for token in tokens if token["is_final_label"])
    assert final["decoded_piece"] == "A"
    assert tokens[final["position"] - 1]["is_answer_prediction_position"]
    assert tokens[-1]["is_last_generated"]
    assert tokens[-1]["token_id"] == tokenizer.eos_token_id
    assert tokens[-1]["position"] == len(row["prompt"]["input_ids"] + row["generated_ids"]) - 1
    assert worker.selected_positions(tokens, 1) == list(range(len(tokens)))
    sampled = worker.selected_positions(tokens, 100)
    assert final["position"] in sampled and tokens[-1]["position"] in sampled


@pytest.mark.parametrize("outcome,answer", [("format_error", None), ("truncated", "A")])
def test_invalid_or_truncated_explanations_do_not_get_validated_answer_tags(outcome, answer):
    tokenizer = CharacterTokenizer()
    text = "A is wrong; B"
    row = {
        "prompt": worker.make_prompt(tokenizer, case(), False),
        "generated_ids": tokenizer(text + "<eos>")["input_ids"],
        "score_text": text,
        "outcome": outcome,
        "answer": answer,
    }
    tokens = worker.token_annotations(tokenizer, case(), row)
    assert any("generation_final" in token["regions"] for token in tokens)
    assert not any(token["is_final_label"] for token in tokens)
    assert not any(token["is_answer_prediction_position"] for token in tokens)


def test_validated_final_tags_mark_only_actual_choice_not_answer_prefix():
    tokenizer = CharacterTokenizer()
    text = "Answer: A"
    row = {
        "prompt": worker.make_prompt(tokenizer, case(), False),
        "generated_ids": tokenizer(text + "<eos>")["input_ids"],
        "score_text": text,
        "outcome": "correct",
        "answer": "A",
    }
    tokens = worker.token_annotations(tokenizer, case(), row)
    final = [token for token in tokens if token["is_final_label"]]
    predictions = [token for token in tokens if token["is_answer_prediction_position"]]
    assert len(final) == len(predictions) == 1
    assert final[0]["char_offset"] == [8, 9]
    assert predictions[0]["position"] == final[0]["position"] - 1


def test_teacher_forced_hooks_capture_every_block_and_last_generated_token(tmp_path):
    tokenizer = CharacterTokenizer()
    model = ToyModel(tokenizer)
    path, blocks = worker.resolve_blocks(model, 2)
    assert path == "model.language_model.layers"
    ids = [10, 20, 30, 40]
    receipts, _ = worker.capture_states(model, blocks, ids, list(range(4)), tmp_path, 2)
    assert model.seen_ids == [[ids]]
    assert [item["layer"] for item in receipts] == [0, 1]
    first = torch.load(receipts[0]["path"], weights_only=True)
    last = torch.load(receipts[1]["path"], weights_only=True)
    assert first["hidden"].shape == (4, 2)
    assert first["hidden"][-1].tolist() == [41.0, 81.0]
    assert last["hidden"][-1].tolist() == [43.0, 83.0]
    assert last["positions"].tolist() == [0, 1, 2, 3]
    assert all(not block._forward_hooks for block in blocks)


def test_tensor_block_output_keeps_batch_axis():
    hidden = torch.randn(1, 5, 2)
    assert worker.hidden_from_output(hidden).shape == (1, 5, 2)
    assert worker.hidden_from_output((hidden,)).shape == (1, 5, 2)
    with pytest.raises(ValueError):
        worker.hidden_from_output(hidden[0])


def test_corrected_sparse_encoder_stable_ties_reconstruction_and_normalized_metrics():
    sae = worker.validate_sae_tensors(toy_sae(), 2, 2)
    result, stats = worker.encode_metrics(torch.tensor([[2.0, 1.0]]), sae, 2)
    assert result["feature_ids"].tolist() == [[0, 1]]
    assert result["feature_values"].tolist() == [[2.0, 2.0]]
    metrics = result["metrics"]
    assert metrics["reconstruction_error_sq"].item() == 100**2 + 101**2
    assert metrics["activation_sum"].item() == 4
    assert metrics["pre_topk_relu_sum"].item() == 5
    assert metrics["firing_fraction"].item() == 0.5
    assert metrics["contribution_norm_sum_over_hidden_l2"].item() == pytest.approx(4 / 5**0.5)
    assert stats["hidden_sum"].tolist() == [2.0, 1.0]
    assert stats["error_sq_sum"] == 20201


def test_relu_rejects_absolute_ranking_and_zero_fillers_are_not_firing():
    result, _ = worker.encode_metrics(torch.tensor([[-1.0, -2.0]]), toy_sae(), 2)
    assert result["feature_ids"].tolist() == [[3, 0]]
    assert result["feature_values"].tolist() == [[1.0, 0.0]]
    assert result["metrics"]["n_firing"].item() == 1


def test_zero_norm_and_centered_fvu_denominators_are_explicit():
    result, _ = worker.encode_metrics(torch.zeros(1, 2), toy_sae(), 2)
    assert not result["valid_hidden_norm"].item()
    assert worker.centered_fvu(2, torch.tensor([4.0, 0.0]), 10.0, 4.0) == 2.0
    assert worker.centered_fvu(1, torch.tensor([1.0, 0.0]), 1.0, 4.0) is None
    assert worker.centered_fvu(2, torch.tensor([2.0, 0.0]), 2.0, 4.0) is None


def test_checkpoint_orientation_dtype_and_unknown_scaling_are_checked():
    state = toy_sae()
    state["W_dec"] = state["W_dec"].T
    with pytest.raises(ValueError, match="orientation"):
        worker.validate_sae_tensors(state, 2, 2)
    state = toy_sae()
    state["W_enc"] = state["W_enc"].half()
    with pytest.raises(ValueError, match="FP32"):
        worker.validate_sae_tensors(state, 2, 2)
    state = toy_sae()
    state["activation_scale"] = 2
    with pytest.raises(ValueError, match="normalization"):
        worker.validate_sae_tensors(state, 2, 2)


def test_config_requires_pins_and_all_layer_coverage():
    config = {"model_revision": "a" * 40, "sae_entries": []}
    worker.validate_config(config)
    bad = copy.deepcopy(config)
    bad["model_revision"] = "main"
    with pytest.raises(ValueError, match="pinned"):
        worker.validate_config(bad)
    bad = copy.deepcopy(config)
    bad["sae_entries"] = [{"variant": "k50", "revision": "b" * 40, "layer": 0, "top_k": 50}]
    with pytest.raises(ValueError, match="ALL 24"):
        worker.validate_config(bad)


def test_private_checkpoint_context_never_deletes_preexisting_file(tmp_path):
    path = tmp_path / "preexisting.pt"
    path.write_bytes(b"existing checkpoint")
    with worker.checkpoint_files({"checkpoint_path": str(path)}, {}, tmp_path) as (
        checkpoint,
        metadata,
    ):
        assert checkpoint == path and metadata is None
    assert path.read_bytes() == b"existing checkpoint"


def test_frozen_receipt_rejects_dataset_changes_and_limit_keeps_full_smoke_plan(tmp_path):
    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps({"cases": [case()]}))
    config = {
        "dataset_path": str(dataset),
        "output_dir": str(tmp_path / "out"),
        "model_revision": "a" * 40,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    cases = worker.load_cases(dataset)
    receipt = worker.freeze_run(config, config_path, cases)
    assert receipt["selected_cases_sha256"] == worker.digest(cases)
    assert worker.freeze_run(config, config_path, cases) == receipt
    dataset.write_text(json.dumps({"cases": [{**case(), "question": "Changed"}]}))
    with pytest.raises(ValueError, match="Frozen"):
        worker.freeze_run(config, config_path, cases)

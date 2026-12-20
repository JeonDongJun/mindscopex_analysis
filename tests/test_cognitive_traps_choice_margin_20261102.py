"""Tiny synthetic logits/tokenizers only; never load or run a real model."""

import copy
import hashlib
import json
import math

import pytest
import torch

from experiments.jobs import cognitive_traps_choice_margin_20261102 as diagnostic


def test_full_vocabulary_mass_is_distinct_from_four_choice_confidence():
    # Unnormalized masses 1,2,3,4 for A-D plus 10 for a nonchoice token.
    logits = torch.log(torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0]))
    result = diagnostic.choice_metrics(logits, [0, 1, 2, 3], "A", "B")
    assert list(result["label_probs_full_vocabulary"].values()) == pytest.approx(
        [0.05, 0.10, 0.15, 0.20]
    )
    assert list(result["label_probs_conditional_on_ABCD"].values()) == pytest.approx(
        [0.10, 0.20, 0.30, 0.40]
    )
    assert result["ABCD_probability_mass"] == pytest.approx(0.5)
    assert result["gold_minus_lure_margin"] == pytest.approx(math.log(0.5))
    assert result["raw_vocabulary_argmax_token_id"] == 4
    assert result["top_label"] == "D"
    assert result["label_rank"] == ["D", "C", "B", "A"]
    assert result["third_or_fourth_option_top"] is True


def test_margin_and_probabilities_are_invariant_to_common_logit_shift():
    logits = torch.tensor([-2.0, 0.0, 1.5, 0.5, -3.0, 1.0])
    before = diagnostic.choice_metrics(logits, [3, 2, 0, 5], "B", "D")
    after = diagnostic.choice_metrics(logits + 32.0, [3, 2, 0, 5], "B", "D")
    for field in (
        "label_log_probs_full_vocabulary",
        "label_probs_full_vocabulary",
        "label_probs_conditional_on_ABCD",
    ):
        assert after[field] == pytest.approx(before[field], abs=2e-6)
    assert after["gold_minus_lure_margin"] == before["gold_minus_lure_margin"] == 0.5
    assert before["top_label"] == after["top_label"] == "B"
    assert before["third_or_fourth_option_top"] is False


def test_tied_choice_order_and_vocabulary_argmax_have_explicit_different_orders():
    # Alphabetical choice tie order does not imply the chosen token is globally first.
    result = diagnostic.choice_metrics(torch.zeros(6), [4, 2, 1, 3], "D", "A")
    assert result["label_rank"] == ["A", "B", "C", "D"]
    assert result["raw_vocabulary_argmax_token_id"] == 0
    assert result["gold_minus_lure_margin"] == 0.0
    assert result["ABCD_probability_mass"] == pytest.approx(4 / 6)


def test_extreme_nonchoice_logit_retains_log_probabilities_without_nan():
    result = diagnostic.choice_metrics(
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1000.0]), [0, 1, 2, 3], "A", "D"
    )
    assert result["label_log_probs_full_vocabulary"] == dict.fromkeys("ABCD", -1000.0)
    assert result["label_probs_conditional_on_ABCD"] == dict.fromkeys("ABCD", 0.25)
    assert result["ABCD_probability_mass"] == 0.0
    assert all(math.isfinite(v) for v in result["label_log_probs_full_vocabulary"].values())


@pytest.mark.parametrize(
    ("logits", "ids", "gold", "lure"),
    (
        (torch.zeros(2, 4), [0, 1, 2, 3], "A", "B"),
        (torch.zeros(4), [0, 1, 2], "A", "B"),
        (torch.zeros(4), [0, 1, 2, 2], "A", "B"),
        (torch.zeros(4), [-1, 1, 2, 3], "A", "B"),
        (torch.zeros(4), [0, 1, 2, 4], "A", "B"),
        (torch.zeros(4), [False, 1, 2, 3], "A", "B"),
        (torch.zeros(4), [0, 1, 2, 3], "A", "A"),
        (torch.zeros(4), [0, 1, 2, 3], "E", "B"),
        (torch.tensor([0.0, float("nan"), 0.0, 0.0]), [0, 1, 2, 3], "A", "B"),
        (torch.tensor([0.0, 0.0, 0.0, float("inf")]), [0, 1, 2, 3], "A", "B"),
    ),
)
def test_invalid_metric_inputs_fail_before_emitting_measurements(logits, ids, gold, lure):
    with pytest.raises(ValueError):
        diagnostic.choice_metrics(logits, ids, gold, lure)


@pytest.fixture
def synthetic_inputs():
    cases, rows = [], []
    for index, label in enumerate("ABCD"):
        case = {
            "case_id": f"SYNTHETIC_case_{index}",
            "scenario_id": "SYNTHETIC_world",
            "family": "SYNTHETIC_family",
            "condition": ("trap", "clean", "counterfactual", "counterfactual_clean")[index],
            "correct_answer": "A",
            "lure_answer": "B",
        }
        ids = [10 * (index + 1), 99]
        rows.append(
            {
                **case,
                "mode": "off",
                "enable_thinking": False,
                "status": "ok",
                "max_new_tokens": 64,
                "prompt": {"initial_thinking": False},
                "scoring_protocol": diagnostic.SCORING_PROTOCOL,
                "run_key": hashlib.sha256(case["case_id"].encode()).hexdigest()[:20] + "_off",
                "generated_ids": ids,
                "generated_ids_sha256": diagnostic.digest(ids),
                "generated_tokens": 2,
                "generation_stop_ids": [99],
                "eos_terminated": True,
                "finish_reason": "eos",
                "score_text": label,
                "answer": label,
                "outcome": "correct" if label == "A" else "lure" if label == "B" else "other",
            }
        )
        cases.append(case)
    return cases, rows


def test_input_regrading_accepts_all_four_labels_and_never_reads_raw_completion(synthetic_inputs):
    cases, rows = synthetic_inputs
    for row in rows:
        row["raw_completion"] = "SYNTHETIC misleading raw text B<|im_end|>"
    observed = diagnostic.validate_inputs(cases, rows)
    assert set(observed) == {c["case_id"] for c in cases}
    assert [r["outcome"] for r in observed.values()] == ["correct", "lure", "other", "other"]
    assert [diagnostic.validate_saved_choice(r, [10, 20, 30, 40], [99]) for r in rows] == list(
        "ABCD"
    )


def test_input_corruptions_fail_before_any_logits_are_read(synthetic_inputs):
    cases, original = synthetic_inputs
    mutations = (
        ("mode", "on", "Only native OFF"),
        ("enable_thinking", True, "Only native OFF"),
        ("max_new_tokens", 2048, "frozen budget"),
        ("status", "error", "frozen budget"),
        ("family", "different", "metadata mismatch"),
        ("run_key", "incorrect_off", "run key mismatch"),
        ("scoring_protocol", "SYNTHETIC_wrong_protocol", "scoring protocol"),
        ("generated_ids_sha256", "0" * 64, "token IDs or hash"),
        ("generated_tokens", 3, "token IDs or hash"),
        ("score_text", "<think>A</think>B", "one visible final"),
        ("score_text", "A because", "one visible final"),
        ("answer", "B", "grading mismatch"),
        ("outcome", "lure", "grading mismatch"),
        ("eos_terminated", False, "EOS-completed"),
        ("finish_reason", "length", "EOS-completed"),
    )
    for field, value, message in mutations:
        rows = copy.deepcopy(original)
        rows[0][field] = value
        with pytest.raises(ValueError, match=message):
            diagnostic.validate_inputs(cases, rows)
    rows = copy.deepcopy(original)
    rows[0]["prompt"]["initial_thinking"] = True
    with pytest.raises(ValueError, match="native OFF prompt"):
        diagnostic.validate_inputs(cases, rows)


def test_input_coverage_and_uniqueness_are_exact(synthetic_inputs):
    cases, rows = synthetic_inputs
    examples = (
        (cases + [cases[0]], rows, "Duplicate authored"),
        (cases, rows + [rows[0]], "Duplicate or unexpected"),
        (cases, rows[:-1], "every authored case"),
        (cases[:-1], rows, "Duplicate or unexpected"),
    )
    for authored, observed, message in examples:
        with pytest.raises(ValueError, match=message):
            diagnostic.validate_inputs(authored, observed)


class SyntheticTokenizer:
    """A tiny stand-in that can deliberately change only a contextual prefix."""

    def __init__(self, *, split_label=False, wrong_decode=False, prefix_change=None):
        self.split_label = split_label
        self.wrong_decode = wrong_decode
        self.prefix_change = prefix_change

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        label = text[-1]
        token = 10 * ("ABCD".index(label) + 1)
        if len(text) == 1:
            return [token, 88] if self.split_label else [token]
        prefix = [1, 2] if self.prefix_change != label else [1, 999]
        return prefix + [token]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "wrong" if self.wrong_decode else "ABCD"[ids[0] // 10 - 1]


def test_single_token_labels_require_exact_roundtrip_without_fallback():
    assert diagnostic.label_token_ids(SyntheticTokenizer()) == [10, 20, 30, 40]
    for tokenizer in (SyntheticTokenizer(split_label=True), SyntheticTokenizer(wrong_decode=True)):
        with pytest.raises(ValueError, match="Single-token"):
            diagnostic.label_token_ids(tokenizer)


def test_standalone_label_tokens_do_not_override_contextual_prefix_retokenization():
    prompt = {"text": "SYNTHETIC PROMPT ", "input_ids": [1, 2]}
    diagnostic.validate_native_prefix(SyntheticTokenizer(), prompt, [10, 20, 30, 40])
    for label in "ABCD":
        tokenizer = SyntheticTokenizer(prefix_change=label)
        assert diagnostic.label_token_ids(tokenizer) == [10, 20, 30, 40]
        with pytest.raises(ValueError, match="changes the saved prefix"):
            diagnostic.validate_native_prefix(tokenizer, prompt, [10, 20, 30, 40])
    with pytest.raises(ValueError, match="distinct"):
        diagnostic.validate_native_prefix(SyntheticTokenizer(), prompt, [10, 20, 20, 40])


def test_first_token_label_and_pinned_eos_are_bound_to_the_saved_response(synthetic_inputs):
    cases, rows = synthetic_inputs
    wrong_first = copy.deepcopy(rows)
    wrong_first[0]["generated_ids"][0] = 20
    wrong_first[0]["generated_ids_sha256"] = diagnostic.digest(wrong_first[0]["generated_ids"])
    # Hashes and visible regrading alone cannot identify a different first token.
    diagnostic.validate_inputs(cases, wrong_first)
    with pytest.raises(ValueError, match="first generated token"):
        diagnostic.validate_saved_choice(wrong_first[0], [10, 20, 30, 40], [99])
    for ids, stop_ids in (([10, 99, 99], [99]), ([88, 99], [99]), ([10, 77], [77])):
        wrong = copy.deepcopy(rows[0])
        wrong.update(generated_ids=ids, generation_stop_ids=stop_ids)
        with pytest.raises(ValueError, match="immediately then pinned EOS"):
            diagnostic.validate_saved_choice(wrong, [10, 20, 30, 40], [99])


@pytest.mark.parametrize(
    ("constant", "message"),
    (
        ("WORKER_SHA256", "behavior worker SHA"),
        ("DATASET_SHA256", "192-case dataset SHA"),
        ("REFERENCE_MODEL_SHA256", "model receipt SHA"),
    ),
)
def test_registered_source_gates_run_before_importing_or_loading_a_model(
    tmp_path, monkeypatch, constant, message
):
    worker, dataset, receipt = (tmp_path / n for n in ("worker.py", "cases.json", "model.json"))
    worker.write_text("# SYNTHETIC ONLY, never imported\n", encoding="utf-8")
    dataset.write_text(json.dumps({"cases": []}), encoding="utf-8")
    receipt.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    for name, path in (
        ("WORKER_SHA256", worker),
        ("DATASET_SHA256", dataset),
        ("REFERENCE_MODEL_SHA256", receipt),
    ):
        monkeypatch.setattr(diagnostic, name, diagnostic.sha(path))
    monkeypatch.setattr(diagnostic, constant, "0" * 64)

    def forbid_import(*args, **kwargs):
        raise AssertionError("A rejected input must not import or load the real model worker")

    monkeypatch.setattr(diagnostic.importlib.util, "spec_from_file_location", forbid_import)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=message):
        diagnostic.main(
            [
                "--worker",
                str(worker),
                "--dataset",
                str(dataset),
                "--behavior",
                str(dataset),
                "--reference-model-receipt",
                str(receipt),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()

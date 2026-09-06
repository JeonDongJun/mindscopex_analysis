from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.choice_scoring import constrained_choice_margin


class _Tokenizer:
    eos_token_id = 9
    pad_token_id = 0

    def __init__(self, encodings: dict[str, list[int]]) -> None:
        self.encodings = encodings
        self.calls: list[tuple[list[dict], dict]] = []

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        self.assert_no_special_tokens = not add_special_tokens
        return self.encodings[text]

    def apply_chat_template(self, messages: list[dict], **kwargs):
        self.calls.append((messages, kwargs))
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        }


class _Model:
    def __init__(self, logits_by_last_token: dict[int, dict[int, float]]) -> None:
        self.embedding = SimpleNamespace(weight=torch.zeros(1))
        self.logits_by_last_token = logits_by_last_token
        self.seen_input_ids: list[list[int]] = []

    def get_input_embeddings(self):
        return self.embedding

    def __call__(self, *, input_ids, attention_mask, use_cache):
        self.seen_input_ids.append(input_ids[0].tolist())
        self.use_cache = use_cache
        self.attention_mask = attention_mask
        logits = torch.zeros((1, input_ids.shape[-1], 12))
        for token_id, value in self.logits_by_last_token[input_ids[0, -1].item()].items():
            logits[0, -1, token_id] = value
        return SimpleNamespace(logits=logits)


def _case(correct: str = "A", lure: str = "B") -> LureCase:
    return LureCase(
        case_id="case",
        family="fixture",
        prompt="Question\nAnswer:",
        correct_answer=f" {correct}",
        lure_answer=f" {lure}",
    )


class ChoiceScoringTests(unittest.TestCase):
    def test_scores_the_first_divergent_token_in_chat_no_thinking_context(self) -> None:
        tokenizer = _Tokenizer({"A": [4], "B": [5]})
        model = _Model({2: {4: 1.0, 5: 3.5}})

        score = constrained_choice_margin(model, tokenizer, _case())

        self.assertEqual(score.input_tokens, 2)
        self.assertEqual(score.common_prefix_ids, ())
        self.assertAlmostEqual(score.margin, 2.5)
        self.assertEqual(score.preferred_answer, "lure")
        self.assertEqual(model.seen_input_ids, [[1, 2]])
        self.assertFalse(model.use_cache)
        self.assertFalse(tokenizer.calls[0][1]["enable_thinking"])

    def test_shared_answer_prefix_is_appended_before_the_branch_readout(self) -> None:
        tokenizer = _Tokenizer({"A": [6, 4], "B": [6, 5]})
        model = _Model({6: {4: 4.0, 5: 1.0}})

        score = constrained_choice_margin(model, tokenizer, _case())

        self.assertEqual(score.common_prefix_ids, (6,))
        self.assertEqual(model.seen_input_ids, [[1, 2, 6]])
        self.assertEqual(model.attention_mask.tolist(), [[1, 1, 1]])
        self.assertEqual(score.preferred_answer, "correct")

    def test_answer_that_ends_at_the_shared_prefix_competes_with_eos(self) -> None:
        tokenizer = _Tokenizer({"A": [6], "B": [6, 5]})
        model = _Model({6: {9: 4.0, 5: 2.0}})

        score = constrained_choice_margin(model, tokenizer, _case())

        self.assertEqual(score.correct_branch_token_id, 9)
        self.assertEqual(score.lure_branch_token_id, 5)
        self.assertEqual(score.preferred_answer, "correct")

    def test_token_identical_answers_are_rejected(self) -> None:
        tokenizer = _Tokenizer({"A": [4], "B": [4]})
        model = _Model({2: {4: 1.0}})

        with self.assertRaisesRegex(ValueError, "token-identical"):
            constrained_choice_margin(model, tokenizer, _case())


if __name__ == "__main__":
    unittest.main()

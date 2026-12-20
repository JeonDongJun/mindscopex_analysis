from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from mindscopex_analysis.activation_patching import (
    bidirectional_choice_layer_patch,
    capture_layer_vectors,
    find_text_token_anchor,
    logits_with_layer_patch,
    residual_choice_direction_transfer,
)
from mindscopex_analysis.cases import LureCase


class _Tokenizer:
    eos_token_id = 9
    pad_token_id = 0

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return {"0": [4], "50": [5]}[text]

    def apply_chat_template(self, messages: list[dict], **kwargs):
        del kwargs
        prompt = str(messages[-1]["content"])
        marker = 1 if "trap" in prompt else 2
        return {
            "input_ids": torch.tensor([[8, marker]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        }


class _AnchorTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        return {
            " died": [21],
            "died": [31],
            " cat": [22],
            "cat": [32],
        }[text]

    def decode(self, ids: list[int], **kwargs) -> str:
        del kwargs
        return {21: " died", 22: " cat", 31: "died", 32: "cat"}[ids[0]]


class _IdentityBlock(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


class _LanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_IdentityBlock(), _IdentityBlock()])


class _ModelRoot(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _LanguageModel()


class _PatchModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(12, 2)
        self.model = _ModelRoot()
        self.logits_to_keep_calls: list[int | None] = []
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[1] = torch.tensor([2.0, 0.0])
            self.embedding.weight[2] = torch.tensor([0.0, 2.0])

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        self.logits_to_keep_calls.append(logits_to_keep)
        hidden = self.embedding(input_ids)
        for block in self.model.language_model.layers:
            hidden = block(hidden)
        logits = torch.zeros((*hidden.shape[:2], 12), device=hidden.device)
        logits[..., 4] = hidden[..., 1]
        logits[..., 5] = hidden[..., 0]
        return SimpleNamespace(logits=logits)


def _case(case_id: str, prompt: str) -> LureCase:
    return LureCase(
        case_id=case_id,
        family="fixture",
        prompt=prompt,
        correct_answer=" 0",
        lure_answer=" 50",
    )


class ActivationPatchingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _PatchModel()
        self.trap_inputs = {
            "input_ids": torch.tensor([[8, 1]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        }

    def test_captures_layers_and_always_removes_hooks(self) -> None:
        logits, vectors = capture_layer_vectors(
            self.model,
            self.trap_inputs,
            [0, 1],
            token_index=1,
        )

        self.assertEqual(logits.shape, (12,))
        self.assertEqual(set(vectors), {0, 1})
        self.assertEqual(vectors[0].tolist(), [2.0, 0.0])
        self.assertEqual(self.model.logits_to_keep_calls, [1])
        for block in self.model.model.language_model.layers:
            self.assertFalse(block._forward_hooks)

    def test_partial_hook_setup_is_cleaned_up_when_a_later_layer_is_invalid(self) -> None:
        with self.assertRaises(IndexError):
            capture_layer_vectors(
                self.model,
                self.trap_inputs,
                [0, 99],
                token_index=1,
            )

        for block in self.model.model.language_model.layers:
            self.assertFalse(block._forward_hooks)

    def test_one_layer_patch_replaces_only_the_requested_token(self) -> None:
        logits = logits_with_layer_patch(
            self.model,
            self.trap_inputs,
            layer=0,
            token_index=1,
            replacement=torch.tensor([0.0, 3.0]),
        )

        self.assertEqual(float(logits[4]), 3.0)
        self.assertEqual(float(logits[5]), 0.0)
        self.assertFalse(self.model.model.language_model.layers[0]._forward_hooks)

    def test_self_patch_reproduces_the_baseline_logits(self) -> None:
        baseline, vectors = capture_layer_vectors(
            self.model,
            self.trap_inputs,
            [0],
            token_index=1,
        )
        patched = logits_with_layer_patch(
            self.model,
            self.trap_inputs,
            layer=0,
            token_index=1,
            replacement=vectors[0],
        )

        torch.testing.assert_close(patched, baseline)

    def test_bidirectional_sweep_flips_the_fixture_choice(self) -> None:
        result = bidirectional_choice_layer_patch(
            self.model,
            _Tokenizer(),
            _case("trap", "trap prompt"),
            _case("clean", "clean prompt"),
            [0, 1],
        )

        self.assertEqual(result["trap_baseline"]["preferred_answer"], "lure")
        self.assertEqual(result["clean_baseline"]["preferred_answer"], "correct")
        self.assertEqual(result["trap_common_prefix_tokens"], 0)
        self.assertEqual(result["clean_common_prefix_tokens"], 0)
        self.assertEqual(result["trap_patch_token_index"], 1)
        self.assertEqual(result["clean_patch_token_index"], 1)
        self.assertEqual(len(result["layers"]), 2)
        for row in result["layers"]:
            self.assertTrue(row["clean_to_trap_flip"])
            self.assertTrue(row["trap_to_clean_flip"])
            self.assertLess(row["clean_to_trap_margin"], 0.0)
            self.assertGreater(row["trap_to_clean_margin"], 0.0)

    def test_residual_direction_uses_both_signs_and_identity_control(self) -> None:
        trap = _case("trap", "trap prompt")
        clean = _case("clean", "clean prompt")

        result = residual_choice_direction_transfer(
            self.model,
            _Tokenizer(),
            trap,
            clean,
            trap,
            clean,
            [0],
            [1.0],
        )

        self.assertTrue(result["source_trap_equals_evaluation_trap"])
        self.assertEqual(len(result["rows"]), 6)
        by_key = {
            (row["recipient"], row["signed_alpha"]): row for row in result["rows"]
        }
        self.assertAlmostEqual(
            by_key[("evaluation_trap", 0.0)]["margin_delta"],
            0.0,
        )
        self.assertTrue(by_key[("evaluation_trap", 1.0)]["target_flip"])
        self.assertFalse(by_key[("evaluation_trap", -1.0)]["flip_from_baseline"])
        self.assertTrue(by_key[("evaluation_clean", -1.0)]["target_flip"])
        self.assertFalse(by_key[("evaluation_clean", 1.0)]["flip_from_baseline"])
        self.assertAlmostEqual(
            result["layer_diagnostics"][0]["source_evaluation_direction_cosine"],
            1.0,
        )

    def test_residual_direction_rejects_invalid_alpha(self) -> None:
        trap = _case("trap", "trap prompt")
        clean = _case("clean", "clean prompt")
        with self.assertRaisesRegex(ValueError, "alphas"):
            residual_choice_direction_transfer(
                self.model,
                _Tokenizer(),
                trap,
                clean,
                trap,
                clean,
                [0],
                [0.0],
            )


class TokenAnchorTests(unittest.TestCase):
    def test_prefers_leading_space_tokenization_and_selects_occurrence(self) -> None:
        anchor = find_text_token_anchor(
            _AnchorTokenizer(),
            torch.tensor([[8, 22, 9, 22, 21]]),
            "cat",
            occurrence=1,
        )

        self.assertEqual(anchor.token_index, 3)
        self.assertEqual(anchor.token_id, 22)
        self.assertEqual(anchor.token_text, " cat")
        self.assertEqual(anchor.matched_text, " cat")

    def test_falls_back_to_bare_tokenization(self) -> None:
        anchor = find_text_token_anchor(_AnchorTokenizer(), [31, 9], "died")
        self.assertEqual(anchor.token_index, 0)
        self.assertEqual(anchor.matched_text, "died")

    def test_rejects_missing_or_negative_occurrence(self) -> None:
        with self.assertRaisesRegex(ValueError, "could not find"):
            find_text_token_anchor(_AnchorTokenizer(), [8, 9], "cat")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            find_text_token_anchor(_AnchorTokenizer(), [22], "cat", occurrence=-1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import torch
from torch import nn

from mindscopex_analysis.generation_patching import (
    norm_matched_random_state,
    prefill_state_hook,
)


class GenerationPatchingTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.hidden = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)

    def context(self, **kwargs):
        return prefill_state_hook(
            self.model, [0], prompt_length=3, block_path_template="layers.{layer}", **kwargs
        )

    def test_replaces_only_last_prefill_token_and_never_decoding(self):
        replacement = torch.tensor([80.0, 90.0, 100.0, 110.0])
        with self.context(replacements={0: replacement}) as trace:
            patched = self.model.layers[0](self.hidden)
            self.assertTrue(torch.equal(patched[0, -1], replacement))
            self.assertTrue(torch.equal(patched[:, :-1], self.hidden[:, :-1]))
            for length in (1, 3, 4):
                decode = torch.ones(1, length, 4)
                self.assertIs(self.model.layers[0](decode), decode)
        self.assertEqual(trace.calls, {0: 1})
        self.assertTrue(torch.equal(trace.vectors[0], self.hidden[0, -1]))
        self.assertFalse(self.model.layers[0]._forward_hooks)

    def test_identity_patch_is_exact(self):
        with self.context(replacements={0: self.hidden[0, -1]}):
            self.assertTrue(torch.equal(self.model.layers[0](self.hidden), self.hidden))

    def test_semantic_position_only_changes_selected_prompt_token(self):
        with self.context(token_index=1, replacements={0: torch.zeros(4)}) as trace:
            output = self.model.layers[0](self.hidden)
            torch.testing.assert_close(output[0, 0], self.hidden[0, 0])
            torch.testing.assert_close(output[0, 2], self.hidden[0, 2])
            torch.testing.assert_close(output[0, 1], torch.zeros(4))
            torch.testing.assert_close(trace.vectors[0], self.hidden[0, 1])
        for index in (-1, 3):
            with self.assertRaises(ValueError), self.context(token_index=index):
                self.model.layers[0](self.hidden)

    def test_invalid_prefill_and_missing_calls_raise_and_clean_up(self):
        with self.assertRaises(ValueError), self.context():
            self.model.layers[0](torch.zeros(1, 1, 4))
        self.assertFalse(self.model.layers[0]._forward_hooks)
        with self.assertRaises(RuntimeError), self.context():
            pass
        self.assertFalse(self.model.layers[0]._forward_hooks)

    def test_exception_and_partial_setup_clean_up(self):
        with self.assertRaises(RuntimeError), self.context():
            raise RuntimeError("generation failed")
        with (
            self.assertRaises(IndexError),
            prefill_state_hook(
                self.model,
                [0, 99],
                prompt_length=3,
                block_path_template="layers.{layer}",
            ),
        ):
            pass
        self.assertFalse(self.model.layers[0]._forward_hooks)

    def test_tuple_output_preserved(self):
        class TupleBlock(nn.Module):
            def forward(self, x):
                return x, "cache"

        self.model.layers[0] = TupleBlock()
        with self.context(replacements={0: torch.zeros(4)}):
            output = self.model.layers[0](self.hidden)
        self.assertEqual(output[1], "cache")
        self.assertEqual(float(output[0][0, -1].norm()), 0.0)

    def test_random_delta_norm_and_seed(self):
        own = torch.zeros(100)
        donor = torch.ones(100)
        first = norm_matched_random_state(own, donor, seed=13)
        self.assertAlmostEqual(float((first - own).norm()), float((donor - own).norm()), places=5)
        self.assertTrue(torch.equal(first, norm_matched_random_state(own, donor, seed=13)))
        self.assertFalse(torch.equal(first, norm_matched_random_state(own, donor, seed=14)))
        self.assertTrue(torch.equal(own, norm_matched_random_state(own, own, seed=13)))


if __name__ == "__main__":
    unittest.main()

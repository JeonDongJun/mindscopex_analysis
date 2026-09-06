from __future__ import annotations

import unittest
from collections import Counter

import torch
from torch import nn

from mindscopex_analysis import (
    case_group_key,
    family_balanced_subset,
    find_decoder_block,
    note_field,
    null_summary,
    split_lure_cases,
    stratum_from_note,
    summarize_answer_labels,
)
from mindscopex_analysis.cases import LureCase
from mindscopex_analysis.research import _binary_choice_completion, _generate_labels


def _case(
    case_id: str,
    family: str,
    *,
    pair_id: str = "",
    condition: str = "hostile",
    note: str = "",
) -> LureCase:
    return LureCase(
        case_id=case_id,
        family=family,
        prompt=f"{case_id}?\nAnswer:",
        correct_answer=" a",
        lure_answer=" b",
        pair_id=pair_id,
        condition=condition,
        note=note,
    )


def _multi_surface_cases() -> list[LureCase]:
    """One family, several seeds, three surfaces each -- the canonical shape."""

    return [
        _case(
            f"seed{index:02d}__{condition}",
            "meme",
            pair_id=f"seed{index:02d}",
            condition=condition,
            note=f"status=x; qwen27b_status={'fires' if index < 4 else 'silent'}",
        )
        for index in range(8)
        for condition in ("original", "backgrounded", "focused")
    ]


class SplitLureCasesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [
            _case(f"{family}_{index:03d}", family)
            for family in ("difference", "rate", "growth")
            for index in range(20)
        ]

    def test_split_is_deterministic(self) -> None:
        a_train, a_test = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        b_train, b_test = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        self.assertEqual([c.case_id for c in a_train], [c.case_id for c in b_train])
        self.assertEqual([c.case_id for c in a_test], [c.case_id for c in b_test])

    def test_split_is_disjoint_and_complete(self) -> None:
        train, test = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        train_ids = {c.case_id for c in train}
        test_ids = {c.case_id for c in test}
        self.assertEqual(train_ids & test_ids, set())
        self.assertEqual(train_ids | test_ids, {c.case_id for c in self.cases})
        self.assertTrue(train and test)

    def test_seed_changes_the_split(self) -> None:
        train0, _ = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        train1, _ = split_lure_cases(self.cases, train_frac=0.6, seed=1)
        self.assertNotEqual([c.case_id for c in train0], [c.case_id for c in train1])

    def test_stratifies_within_each_family(self) -> None:
        train, test = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        for family in ("difference", "rate", "growth"):
            in_family = {c.case_id for c in self.cases if c.family == family}
            covered = {c.case_id for c in train if c.family == family}
            covered |= {c.case_id for c in test if c.family == family}
            self.assertEqual(covered, in_family)
            # roughly train_frac of each family lands in train (loose bound for hashing)
            n_train = sum(1 for c in train if c.family == family)
            self.assertTrue(6 <= n_train <= 18, n_train)

    def test_rejects_degenerate_fraction(self) -> None:
        for bad in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                split_lure_cases(self.cases, train_frac=bad)

    def test_family_balanced_subset_round_robins_families(self) -> None:
        subset = family_balanced_subset(self.cases, max_cases=24)
        counts = Counter(case.family for case in subset)

        self.assertEqual(counts, {"difference": 8, "growth": 8, "rate": 8})
        self.assertEqual(
            [case.family for case in subset[:6]],
            ["difference", "growth", "rate", "difference", "growth", "rate"],
        )

    def test_family_balanced_subset_uses_all_when_uncapped(self) -> None:
        self.assertEqual(family_balanced_subset(self.cases, max_cases=0), self.cases)
        self.assertEqual(family_balanced_subset(self.cases, max_cases=100), self.cases)

    def test_family_balanced_subset_rejects_negative_limit(self) -> None:
        with self.assertRaises(ValueError):
            family_balanced_subset(self.cases, max_cases=-1)


class NullSummaryTests(unittest.TestCase):
    def test_zero_variance_null(self) -> None:
        summary = null_summary(1.0, [0.0, 0.0, 0.0, 0.0])
        self.assertIsNone(summary["z"])
        self.assertEqual(summary["percentile"], 1.0)
        self.assertEqual(summary["null_mean"], 0.0)

    def test_zscore_and_percentile(self) -> None:
        summary = null_summary(2.0, [-1.0, 0.0, 1.0, 2.0])
        self.assertAlmostEqual(summary["null_mean"], 0.5)
        self.assertAlmostEqual(summary["z"], 1.5 / summary["null_std"], places=6)
        self.assertAlmostEqual(summary["percentile"], 0.75)

    def test_empty_null(self) -> None:
        summary = null_summary(1.0, [])
        self.assertEqual(summary["null_n"], 0)
        self.assertIsNone(summary["z"])


class SummarizeAnswerLabelsTests(unittest.TestCase):
    def test_counts_and_rates(self) -> None:
        summary = summarize_answer_labels(["correct", "correct", "lure", "other"])
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["correct"], 2)
        self.assertAlmostEqual(summary["accuracy"], 0.5)
        self.assertAlmostEqual(summary["lure_rate"], 0.25)

    def test_empty(self) -> None:
        summary = summarize_answer_labels([])
        self.assertEqual(summary["accuracy"], 0.0)
        self.assertEqual(summary["lure_rate"], 0.0)


class _ChoiceTokenizer:
    pad_token_id = 0
    eos_token_id = 9

    def __call__(self, _prompt: str, *, return_tensors: str):
        self.assert_return_tensors = return_tensors
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

    def encode(self, answer: str, *, add_special_tokens: bool):
        self.assert_add_special_tokens = add_special_tokens
        return {" a": [3, 5], " b": [3, 6]}[answer]


class _ChoiceModel(nn.Module):
    def __init__(self, final_choice_token: int) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.final_choice_token = final_choice_token

    def generate(self, input_ids, prefix_allowed_tokens_fn, **kwargs):
        self.generate_kwargs = kwargs
        sequence = input_ids.clone()

        first_allowed = prefix_allowed_tokens_fn(0, sequence[0])
        self.assert_first_allowed = first_allowed
        sequence = torch.cat([sequence, torch.tensor([[3]], device=sequence.device)], dim=1)

        choice_allowed = prefix_allowed_tokens_fn(0, sequence[0])
        self.assert_choice_allowed = choice_allowed
        if self.final_choice_token not in choice_allowed:
            raise AssertionError("test model's selected answer was not allowed")
        sequence = torch.cat(
            [sequence, torch.tensor([[self.final_choice_token]], device=sequence.device)],
            dim=1,
        )

        eos_allowed = prefix_allowed_tokens_fn(0, sequence[0])
        self.assert_eos_allowed = eos_allowed
        return torch.cat([sequence, torch.tensor([[9]], device=sequence.device)], dim=1)


class BehavioralBinaryChoiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = _case("choice", "difference")
        self.tokenizer = _ChoiceTokenizer()

    def test_constrains_completion_to_correct_or_lure_trie(self) -> None:
        model = _ChoiceModel(final_choice_token=6)

        answer = _binary_choice_completion(
            model,
            self.tokenizer,
            self.case,
            max_new_tokens=1,
        )

        self.assertEqual(answer, "b")
        self.assertEqual(model.assert_first_allowed, [3])
        self.assertEqual(model.assert_choice_allowed, [5, 6])
        self.assertEqual(model.assert_eos_allowed, [9])
        self.assertGreaterEqual(model.generate_kwargs["max_new_tokens"], 3)
        self.assertTrue(model.generate_kwargs["renormalize_logits"])

    def test_binary_mode_never_emits_other(self) -> None:
        rows = _generate_labels(
            _ChoiceModel(final_choice_token=5),
            self.tokenizer,
            [self.case],
            max_new_tokens=1,
            output_mode="binary_choice",
        )

        self.assertEqual(rows[0]["answer"], "a")
        self.assertEqual(rows[0]["label"], "correct")

    def test_rejects_unknown_output_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "output_mode"):
            _generate_labels(
                _ChoiceModel(final_choice_token=5),
                self.tokenizer,
                [self.case],
                max_new_tokens=1,
                output_mode="unknown",
            )


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])


class _LanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _Inner()


class _Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _LanguageModel()


class FindDecoderBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _Wrapper()

    def test_resolves_via_template_path(self) -> None:
        block = find_decoder_block(
            self.model, 2, block_path_template="model.language_model.layers.{layer}"
        )
        self.assertIs(block, self.model.model.language_model.layers[2])

    def test_resolves_via_named_modules_fallback(self) -> None:
        block = find_decoder_block(self.model, 3, block_path_template="does.not.match.{layer}")
        self.assertIs(block, self.model.model.language_model.layers[3])

    def test_missing_layer_raises(self) -> None:
        with self.assertRaises(ValueError):
            find_decoder_block(self.model, 99, block_path_template="does.not.match.{layer}")

    def test_hookable(self) -> None:
        block = find_decoder_block(
            self.model, 0, block_path_template="model.language_model.layers.{layer}"
        )
        seen: list[int] = []
        handle = block.register_forward_hook(lambda m, i, o: seen.append(1))
        try:
            block(torch.zeros(1, 2))
        finally:
            handle.remove()
        self.assertEqual(seen, [1])


class SplitGroupingTests(unittest.TestCase):
    """A split must not put two surfaces of one item on opposite sides."""

    def setUp(self) -> None:
        self.cases = _multi_surface_cases()

    def test_case_group_key_prefers_pair_id(self) -> None:
        case = self.cases[0]
        self.assertEqual(case_group_key(case), "seed00")
        self.assertEqual(case_group_key(case, "case_id"), "seed00__original")

    def test_case_group_key_falls_back_when_there_is_no_pair(self) -> None:
        self.assertEqual(case_group_key(_case("solo", "f")), "solo")

    def test_case_group_key_rejects_an_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            case_group_key(self.cases[0], "semantic_id")

    def test_every_surface_of_one_item_lands_on_one_side(self) -> None:
        train, test = split_lure_cases(self.cases, train_frac=0.6, seed=0)
        train_pairs = {case.pair_id for case in train}
        test_pairs = {case.pair_id for case in test}

        self.assertEqual(train_pairs & test_pairs, set())
        for side in (train, test):
            counts = Counter(case.pair_id for case in side)
            self.assertTrue(all(count == 3 for count in counts.values()), counts)

    def test_grouping_on_case_id_splits_an_item_apart(self) -> None:
        # The behaviour the default now prevents; kept so the regression is
        # visible rather than assumed.
        train, test = split_lure_cases(
            self.cases, train_frac=0.6, seed=0, group_key="case_id", assignment="bucket"
        )
        train_pairs = {case.pair_id for case in train}
        test_pairs = {case.pair_id for case in test}

        self.assertNotEqual(train_pairs & test_pairs, set())


class SplitStratumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = _multi_surface_cases()

    def test_note_field_reads_a_key(self) -> None:
        case = self.cases[0]
        self.assertEqual(note_field(case, "qwen27b_status"), "fires")
        self.assertEqual(note_field(case, "status"), "x")
        self.assertEqual(note_field(case, "absent"), "")

    def test_note_field_does_not_match_a_key_suffix(self) -> None:
        case = _case("c", "f", note="qwen27b_status=fires")
        self.assertEqual(note_field(case, "status"), "")

    def test_holds_out_items_from_every_stratum(self) -> None:
        train, test = split_lure_cases(
            self.cases,
            train_frac=0.6,
            seed=0,
            stratum_of=stratum_from_note("qwen27b_status"),
        )

        for side in (train, test):
            strata = {note_field(case, "qwen27b_status") for case in side}
            self.assertEqual(strata, {"fires", "silent"})

    def test_quantile_assignment_holds_the_fraction_in_a_small_stratum(self) -> None:
        # Four firing seeds at train_frac 0.6 must be 2 or 3 in train -- never
        # all four, which is what independent hash buckets allowed.
        for seed in range(12):
            train, _ = split_lure_cases(
                self.cases,
                train_frac=0.6,
                seed=seed,
                stratum_of=stratum_from_note("qwen27b_status"),
            )
            firing = {
                case.pair_id for case in train if note_field(case, "qwen27b_status") == "fires"
            }
            self.assertIn(len(firing), (2, 3), f"seed={seed}")

    def test_stratum_defaults_when_the_note_has_no_field(self) -> None:
        cases = [_case(f"c{i}", "f", pair_id=f"c{i}") for i in range(6)]
        train, test = split_lure_cases(
            cases, train_frac=0.5, seed=0, stratum_of=stratum_from_note("missing")
        )
        self.assertEqual(len(train) + len(test), 6)

    def test_rejects_a_group_that_spans_two_strata(self) -> None:
        cases = [
            _case("s__a", "f", pair_id="s", note="qwen27b_status=fires"),
            _case("s__b", "f", pair_id="s", note="qwen27b_status=silent"),
        ]
        with self.assertRaises(ValueError):
            split_lure_cases(cases, train_frac=0.6, stratum_of=stratum_from_note("qwen27b_status"))

    def test_rejects_an_unknown_assignment(self) -> None:
        with self.assertRaises(ValueError):
            split_lure_cases(self.cases, train_frac=0.6, assignment="random")

    def test_bucket_assignment_reproduces_the_legacy_split(self) -> None:
        import hashlib

        cases = [_case(f"{f}_{i:03d}", f) for f in ("a", "b") for i in range(20)]
        train, _ = split_lure_cases(
            cases, train_frac=0.6, seed=0, group_key="case_id", assignment="bucket"
        )
        expected = {
            case.case_id
            for case in cases
            if int(hashlib.sha256(f"0:{case.case_id}".encode()).hexdigest()[:8], 16) % 100 < 60
        }
        self.assertEqual({case.case_id for case in train}, expected)


if __name__ == "__main__":
    unittest.main()

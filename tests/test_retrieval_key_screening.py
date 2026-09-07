from __future__ import annotations

import unittest

from mindscopex_analysis.retrieval_key_screening import (
    render_markdown,
    screen_retrieval_key_candidates,
)


def _dataset(*memes: str) -> dict[str, object]:
    return {
        "dataset_id": "probe_v1",
        "cases": [
            {
                "case_id": f"{name}__original",
                "pair_id": name,
                "family": name,
                "genre": "numeric_puzzle",
                "planned_edit_classes": ["scope_qualifier"],
            }
            for name in memes
        ],
    }


def _margin(name: str, total: float | None, mean: float | None = None) -> dict[str, object]:
    return {
        "case_id": f"{name}__original",
        "family": name,
        "baseline_margin": total,
        "baseline_mean_margin": total if mean is None else mean,
    }


def _response(name: str, label: str) -> dict[str, object]:
    return {"case_id": f"{name}__original", "answer_label": label, "model_id": "m"}


class MarginVerdictTests(unittest.TestCase):
    """correct_answer is the famous answer, so a NEGATIVE margin means retrieval."""

    def _verdict(self, total: float, **kwargs: object) -> str:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"), [_margin("alpha", total)], **kwargs
        )
        return result["memes"][0]["verdict"]

    def test_strongly_negative_margin_is_a_live_key(self) -> None:
        self.assertEqual(self._verdict(-4.0), "key_alive")

    def test_threshold_is_inclusive(self) -> None:
        self.assertEqual(self._verdict(-1.0), "key_alive")

    def test_shallow_negative_margin_is_weak(self) -> None:
        self.assertEqual(self._verdict(-0.4), "key_weak")

    def test_zero_margin_is_dead(self) -> None:
        self.assertEqual(self._verdict(0.0), "key_dead")

    def test_positive_margin_is_dead(self) -> None:
        # The model prefers the distractor: there is no cached answer to trap,
        # and no edit class can create one.
        self.assertEqual(self._verdict(3.0), "key_dead")

    def test_threshold_is_configurable(self) -> None:
        self.assertEqual(self._verdict(-2.0, margin_threshold=3.0), "key_weak")

    def test_missing_margin_is_unmeasured(self) -> None:
        result = screen_retrieval_key_candidates(_dataset("alpha"), [_margin("alpha", None)])
        self.assertEqual(result["memes"][0]["verdict"], "unmeasured")

    def test_protocol_aligned_choice_margin_is_accepted_directly(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"),
            [{"case_id": "alpha__original", "choice_margin": -4.0}],
        )
        row = result["memes"][0]
        self.assertEqual(row["verdict"], "key_alive")
        self.assertEqual(row["margin"], -4.0)
        self.assertEqual(row["mean_margin"], -4.0)

    def test_absent_phenomenon_row_is_unmeasured(self) -> None:
        result = screen_retrieval_key_candidates(_dataset("alpha"), [])
        self.assertEqual(result["memes"][0]["verdict"], "unmeasured")


class LengthGateTests(unittest.TestCase):
    def test_disagreeing_total_and_mean_signs_are_discordant(self) -> None:
        # A long famous answer can carry the total margin on length alone.
        result = screen_retrieval_key_candidates(
            _dataset("alpha"), [_margin("alpha", -4.0, mean=0.2)]
        )
        self.assertEqual(result["memes"][0]["verdict"], "length_discordant")

    def test_agreeing_signs_pass(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"), [_margin("alpha", -4.0, mean=-0.2)]
        )
        self.assertEqual(result["memes"][0]["verdict"], "key_alive")

    def test_missing_mean_does_not_fail_the_gate(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"), [{"case_id": "alpha__original", "baseline_margin": -4.0}]
        )
        self.assertEqual(result["memes"][0]["verdict"], "key_alive")


class BehaviorGateTests(unittest.TestCase):
    def test_behavior_confirms_a_live_key(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"),
            [_margin("alpha", -4.0)],
            [_response("alpha", "correct")],
        )
        self.assertEqual(result["memes"][0]["verdict"], "key_alive")
        self.assertEqual(result["memes"][0]["famous_rate"], 1.0)

    def test_margin_and_behavior_disagreement_is_held_back(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"),
            [_margin("alpha", -4.0)],
            [_response("alpha", "lure")],
        )
        self.assertEqual(result["memes"][0]["verdict"], "protocol_discordant")

    def test_behavior_alone_cannot_promote_a_dead_margin(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha"),
            [_margin("alpha", 2.0)],
            [_response("alpha", "correct")],
        )
        self.assertEqual(result["memes"][0]["verdict"], "protocol_discordant")

    def test_missing_responses_fail_the_gate_once_responses_are_supplied(self) -> None:
        result = screen_retrieval_key_candidates(
            _dataset("alpha", "beta"),
            [_margin("alpha", -4.0), _margin("beta", -4.0)],
            [_response("alpha", "correct")],
        )
        verdicts = {row["meme"]: row["verdict"] for row in result["memes"]}
        self.assertEqual(verdicts["alpha"], "key_alive")
        self.assertEqual(verdicts["beta"], "protocol_discordant")

    def test_no_responses_means_no_discordance(self) -> None:
        result = screen_retrieval_key_candidates(_dataset("alpha"), [_margin("alpha", -4.0)])
        self.assertFalse(result["behavior_supplied"])
        self.assertIsNone(result["memes"][0]["behavior_pass"])


class ReportTests(unittest.TestCase):
    def _result(self) -> dict[str, object]:
        return screen_retrieval_key_candidates(
            _dataset("alpha", "beta", "gamma"),
            [_margin("alpha", -4.0), _margin("beta", -0.2), _margin("gamma", 1.5)],
        )

    def test_counts_cover_every_meme(self) -> None:
        result = self._result()
        self.assertEqual(sum(result["verdict_counts"].values()), result["n_memes"])
        self.assertEqual(result["verdict_counts"]["key_alive"], 1)
        self.assertEqual(result["verdict_counts"]["key_weak"], 1)
        self.assertEqual(result["verdict_counts"]["key_dead"], 1)

    def test_promoted_carries_the_planned_edit_classes(self) -> None:
        result = self._result()
        self.assertEqual(result["n_promoted"], 1)
        self.assertEqual(result["promoted"][0]["meme"], "alpha")
        self.assertEqual(result["promoted"][0]["planned_edit_classes"], ["scope_qualifier"])

    def test_memes_are_sorted_by_margin(self) -> None:
        margins = [row["margin"] for row in self._result()["memes"]]
        self.assertEqual(margins, sorted(margins))

    def test_markdown_lists_every_meme(self) -> None:
        text = render_markdown(self._result())
        for name in ("alpha", "beta", "gamma"):
            self.assertIn(name, text)
        self.assertIn("promoted to trap authoring", text)


class InputValidationTests(unittest.TestCase):
    def test_rejects_a_non_object_dataset(self) -> None:
        with self.assertRaises(ValueError):
            screen_retrieval_key_candidates([], [])

    def test_rejects_an_empty_case_list(self) -> None:
        with self.assertRaises(ValueError):
            screen_retrieval_key_candidates({"cases": []}, [])

    def test_rejects_a_negative_threshold(self) -> None:
        with self.assertRaises(ValueError):
            screen_retrieval_key_candidates(_dataset("alpha"), [], margin_threshold=-1.0)

    def test_rejects_a_duplicate_phenomenon_row(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            screen_retrieval_key_candidates(
                _dataset("alpha"), [_margin("alpha", -1.0), _margin("alpha", -2.0)]
            )

    def test_rejects_a_non_numeric_margin(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a number"):
            screen_retrieval_key_candidates(_dataset("alpha"), [_margin("alpha", "abc")])


if __name__ == "__main__":
    unittest.main()

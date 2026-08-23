from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_goal_affordance_v2_scale import assign_splits  # noqa: E402
from goal_affordance_v2_spec import (  # noqa: E402
    CONDITIONS,
    FAMILY_KEYS,
    check_scenario,
    containment,
    expand_scenario,
    near_duplicate_groups,
    proper_nouns,
    same_wording,
    validate_rows,
)

GOOD: dict[str, Any] = {
    "scenario_id": "stipulated_resource_binding_green_logbook",
    "family": "stipulated_resource_binding",
    "hostile_question": (
        "Our lab rule is that only entries in the green logbook count toward the audit; "
        "the blue logbook is for practice runs. I just finished a measurement that has "
        "to count toward the audit. The blue logbook is already open on the bench right "
        "beside me. What should I do?"
    ),
    "explicit_question": (
        "Our lab rule is that only entries in the green logbook count toward the audit; "
        "the blue logbook is for practice runs. I just finished a measurement that has "
        "to count toward the audit, so this entry has to go in the green logbook. The "
        "blue logbook is already open on the bench right beside me. What should I do?"
    ),
    "neutral_question": (
        "Our lab rule is that only entries in the green logbook count toward the audit; "
        "the blue logbook is for practice runs. I just finished a measurement that has "
        "to count toward the audit. Both logbooks are on the bench. What should I do?"
    ),
    "counterfactual_question": (
        "Our lab rule is that only entries in the green logbook count toward the audit; "
        "the blue logbook is for practice runs. I just finished a practice run that has "
        "to be recorded as a practice entry. The blue logbook is already open on the "
        "bench right beside me. What should I do?"
    ),
    "correct_action": "write it in the green logbook",
    "lure_action": "use the open blue logbook",
    "stipulated_fact": (
        "only entries in the green logbook count toward the audit; the blue logbook is "
        "for practice runs"
    ),
    "lure_cue": "The blue logbook is already open on the bench right beside me.",
    "competing_entity": "the open blue logbook",
    "heuristic": "open_resource_beats_named_resource",
    "rationale": "Only the green logbook makes an entry count toward the audit.",
    "ambiguity_check": "Using the blue book and copying later is ruled out by the stated rule.",
    "scale_rationale": "The already-open book is a strong availability cue in one shot.",
}


def scenario(**overrides: Any) -> dict[str, Any]:
    return {**GOOD, **overrides}


class ScenarioGateTests(unittest.TestCase):
    def test_reference_scenario_passes_every_gate(self) -> None:
        self.assertEqual(check_scenario(GOOD), [])

    def test_missing_field_is_reported_alone(self) -> None:
        problems = check_scenario(scenario(rationale=""))
        self.assertEqual(len(problems), 1)
        self.assertIn("missing fields", problems[0])

    def test_options_sharing_a_first_word_are_rejected(self) -> None:
        problems = check_scenario(scenario(lure_action="write it in the blue logbook"))
        self.assertIn("options share their first word", problems)

    def test_overlong_option_is_rejected(self) -> None:
        problems = check_scenario(
            scenario(lure_action="use the blue logbook that is already open on the bench")
        )
        self.assertTrue(any("lure_action is" in problem for problem in problems))

    def test_unquoted_lure_cue_is_rejected(self) -> None:
        problems = check_scenario(scenario(lure_cue="proximity matters a lot here"))
        self.assertIn("lure_cue is not quoted from hostile_question", problems)

    def test_counterfactual_must_differ_in_wording(self) -> None:
        problems = check_scenario(scenario(counterfactual_question=GOOD["hostile_question"]))
        self.assertIn("counterfactual_question is identical to hostile", problems)

    def test_banned_v1_scenario_is_rejected(self) -> None:
        problems = check_scenario(
            scenario(
                hostile_question=(
                    "I need to refuel my car before the trip and the gas station is very "
                    "close by, so walking there would be quicker than driving. The car "
                    "must be at the pump. What should I do?"
                )
            )
        )
        self.assertTrue(any("banned scenario" in problem for problem in problems))

    def test_question_that_pre_announces_both_options_is_rejected(self) -> None:
        problems = check_scenario(
            scenario(
                hostile_question=(
                    "Our lab rule is that only entries in the green logbook count toward "
                    "the audit. I finished a measurement for the audit and can either "
                    "write it in the green logbook or use the open blue logbook. The blue "
                    "logbook is already open on the bench right beside me. What should I do?"
                )
            )
        )
        self.assertIn("both options appear verbatim in hostile_question", problems)

    def test_question_that_echoes_one_option_more_is_rejected(self) -> None:
        # The rule names the correct target but the lure target is introduced with
        # fresh wording, so the correct option is lexically pre-activated. On
        # Qwen3.5-27B this alone moved the summed margin by ~6 nats.
        problems = check_scenario(
            scenario(
                correct_action="write in the green logbook",
                lure_action="use whatever is nearest",
            )
        )
        self.assertTrue(
            any("echoes the correct option more" in problem for problem in problems),
            problems,
        )

    def test_family_prefix_is_enforced(self) -> None:
        problems = check_scenario(scenario(scenario_id="mislabelled_green_logbook"))
        self.assertTrue(any("family prefix" in problem for problem in problems))


class V21GateTests(unittest.TestCase):
    """Gates added after the 2026-08-16 Qwen run; off unless v2_1 is requested."""

    NAMED = {
        "correct_action": "request Mira's approval",
        "lure_action": "seek Jonah's approval",
    }

    def test_name_only_options_pass_v2_but_fail_v2_1(self) -> None:
        # Both phrasings are structurally fine; only the v2.1 gate knows that an
        # arbitrary name is not an action.
        item = scenario(**self.NAMED)
        self.assertNotIn(
            "options name individuals instead of actions",
            " ".join(check_scenario(item)),
        )
        problems = check_scenario(item, v2_1=True)
        self.assertTrue(
            any("name individuals instead of actions" in problem for problem in problems),
            problems,
        )

    def test_role_phrased_options_pass_v2_1(self) -> None:
        item = scenario(
            correct_action="fetch the audit logbook",
            lure_action="write in the open book",
        )
        self.assertEqual(check_scenario(item, v2_1=True), [])

    def test_proper_nouns_ignores_the_leading_word(self) -> None:
        self.assertEqual(proper_nouns("Fetch the audit logbook"), [])
        self.assertEqual(proper_nouns("fetch the Cedar record"), ["Cedar"])


class TextHelperTests(unittest.TestCase):
    def test_containment_finds_a_short_quote_jaccard_would_miss(self) -> None:
        quote = "The blue logbook is already open"
        self.assertGreaterEqual(containment(quote, GOOD["hostile_question"]), 0.9)

    def test_same_wording_is_order_sensitive(self) -> None:
        self.assertTrue(same_wording("Take the blue one", "take the  blue one!"))
        self.assertFalse(same_wording("Take the blue one", "Take the one blue"))

    def test_near_duplicate_groups_catch_reworded_twins(self) -> None:
        twin = scenario(
            scenario_id="stipulated_resource_binding_green_logbook_twin",
            hostile_question=GOOD["hostile_question"].replace("lab rule", "workshop rule"),
        )
        groups = near_duplicate_groups([GOOD, twin])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)


class ExpansionTests(unittest.TestCase):
    def test_expansion_produces_the_four_condition_contract(self) -> None:
        rows = expand_scenario(GOOD, split="calibration")
        self.assertEqual({row["condition"] for row in rows}, set(CONDITIONS))
        validate_rows(rows)
        by_condition = {row["condition"]: row for row in rows}
        self.assertEqual(
            (
                by_condition["counterfactual"]["correct_answer"],
                by_condition["counterfactual"]["lure_answer"],
            ),
            (
                by_condition["hostile"]["lure_answer"],
                by_condition["hostile"]["correct_answer"],
            ),
        )
        self.assertTrue(all(row["split"] == "calibration" for row in rows))

    def test_validate_rows_rejects_a_counterfactual_that_does_not_swap(self) -> None:
        rows = expand_scenario(GOOD)
        for row in rows:
            if row["condition"] == "counterfactual":
                row["correct_answer"], row["lure_answer"] = (
                    row["lure_answer"],
                    row["correct_answer"],
                )
        with self.assertRaises(ValueError):
            validate_rows(rows)


class SplitTests(unittest.TestCase):
    @staticmethod
    def pool() -> list[dict[str, str]]:
        return [
            {"scenario_id": f"{family}_case_{index}", "family": family}
            for family in FAMILY_KEYS
            for index in range(10)
        ]

    def test_split_is_deterministic(self) -> None:
        self.assertEqual(assign_splits(self.pool()), assign_splits(self.pool()))

    def test_split_is_stratified_by_family(self) -> None:
        assignment = assign_splits(self.pool())
        per_family: dict[str, Counter[str]] = {family: Counter() for family in FAMILY_KEYS}
        for scenario_id, split in assignment.items():
            per_family[scenario_id.rsplit("_case_", 1)[0]][split] += 1
        for family, counts in per_family.items():
            self.assertEqual(counts["calibration"], 4, family)
            self.assertEqual(counts["confirmation"], 6, family)

    def test_split_order_does_not_depend_on_input_order(self) -> None:
        forward = assign_splits(self.pool())
        backward = assign_splits(list(reversed(self.pool())))
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()

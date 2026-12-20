from __future__ import annotations

import unittest

from mindscopex_analysis import (
    HagendorffCRTItem,
    NatureCRTItem,
    available_lure_datasets,
    download_hagendorff_crt150_source,
    download_nature_crt150_source,
    load_all_lure_cases,
    load_lure_dataset,
    lure_dataset_cases,
    lure_dataset_catalog,
    lure_dataset_info,
)

_EXPECTED = {
    "role_target_extension_dev_20261004": 20,
    "canonical_retrieval_keys_v1": 17,
    "canonical_clean_twins_calibration_v1": 14,
    "canonical_clean_twins_confirmation_v1": 14,
    "canonical_trap_candidates_calibration_v1": 22,
    "canonical_trap_candidates_confirmation_v1": 22,
    "canonical_trap_microsearch_calibration_v1": 24,
    "canonical_trap_microsearch_confirmation_v1": 24,
    "canonical_traps_v1": 64,
    "frontier_canonical_ladders_smoke_v1": 12,
    "frontier_canonical_ladders_targeted_v1": 8,
    "frontier_canonical_ladders_validated_v1": 6,
    "frontier_qwen_matched_candidates_v1": 24,
    "frontier_qwen_matched_candidates_round2_v1": 24,
    "frontier_qwen_matched_exploratory_v1": 10,
    "frontier_qwen_matched_validated_v1": 4,
    "trap_clean_rescue_dev_v1": 26,
    "trap_clean_rescue_ab_dev_v1": 39,
    "hagendorff_same_answer_clean_dev_v1": 22,
    "trap_clean_structural_expansion_dev_v1": 18,
    "trap_clean_structural_expansion_dev_v2": 18,
    "crt2": 4,
    "crt_fresh_v1": 30,
    "crt_fresh_v2": 150,
    "crt7_classic": 7,
    "crt_pilot": 9,
    "goal_affordance_dose_v1": 147,
    "goal_affordance_dose_v2": 129,
    "goal_affordance_traps_v1": 240,
    "goal_affordance_traps_v2": 300,
    "goal_affordance_traps_v21": 735,
    "goal_affordance_traps_v2_micro": 4,
    "hagendorff_crt": 150,
    "hagendorff_semantic_illusion": 50,
    "verbal_crt": 10,
    "yax_crt_isomorph": 7,
}


class LureDatasetLoaderTests(unittest.TestCase):
    def test_available_datasets_match_expected_counts(self) -> None:
        self.assertEqual(set(available_lure_datasets()), set(_EXPECTED))
        for name, count in _EXPECTED.items():
            self.assertEqual(len(load_lure_dataset(name)), count, name)

    def test_logprob_margin_cases_have_scoreable_answer_format(self) -> None:
        for info in lure_dataset_catalog():
            if info.scoring != "logprob_margin":
                continue
            for case in load_lure_dataset(info.dataset_id):
                self.assertTrue(case.prompt.endswith("\nAnswer:"), case.case_id)
                self.assertTrue(case.correct_answer.startswith(" "), case.case_id)
                self.assertTrue(case.lure_answer.startswith(" "), case.case_id)
                self.assertNotEqual(
                    case.correct_answer.strip().casefold(),
                    case.lure_answer.strip().casefold(),
                    case.case_id,
                )

    def test_hagendorff_crt_embeds_matched_control(self) -> None:
        cases = load_lure_dataset("hagendorff_crt")
        self.assertTrue(all(case.control_prompt for case in cases))
        first = cases[0]
        self.assertEqual(first.case_id, "hagendorff_crt_difference_001")
        self.assertTrue(first.control_prompt.endswith("\nAnswer:"))
        self.assertNotEqual(first.prompt, first.control_prompt)

    def test_crt_fresh_v1_is_balanced_and_has_validated_controls(self) -> None:
        info = lure_dataset_info("crt_fresh_v1")
        self.assertEqual(
            info.family_counts,
            {"crt_difference": 10, "crt_growth": 10, "crt_rate": 10},
        )
        cases = load_lure_dataset("crt_fresh_v1")
        self.assertTrue(all(case.control_prompt for case in cases))
        self.assertTrue(all("validation=closed_form" in case.note for case in cases))
        self.assertTrue(all("control_answer_equals_lure=true" in case.note for case in cases))

    def test_crt_fresh_v2_is_balanced_and_preserves_pair_metadata(self) -> None:
        info = lure_dataset_info("crt_fresh_v2")
        self.assertEqual(
            info.family_counts,
            {"crt_difference": 50, "crt_growth": 50, "crt_rate": 50},
        )
        cases = load_lure_dataset("crt_fresh_v2")
        self.assertEqual(len({case.pair_id for case in cases}), 150)
        self.assertTrue(all(case.template_id for case in cases))
        self.assertTrue(all(case.condition == "hostile" for case in cases))
        self.assertTrue(all(case.control_prompt for case in cases))
        self.assertTrue(all("validation=closed_form" in case.note for case in cases))

    def test_semantic_illusions_are_premise_rejection(self) -> None:
        info = lure_dataset_info("hagendorff_semantic_illusion")
        self.assertEqual(info.scoring, "premise_rejection")
        cases = load_lure_dataset("hagendorff_semantic_illusion")
        self.assertEqual(cases[0].correct_answer, "")
        self.assertEqual(cases[0].lure_answer, "")
        self.assertIn("reference_answer:", cases[0].note)

    def test_goal_affordance_dataset_is_balanced_and_paired(self) -> None:
        info = lure_dataset_info("goal_affordance_traps_v1")
        self.assertEqual(info.scoring, "binary_choice")
        self.assertEqual(set(info.family_counts.values()), {40})
        cases = load_lure_dataset("goal_affordance_traps_v1")
        self.assertEqual(len({case.pair_id for case in cases}), 60)
        self.assertEqual(
            {case.condition for case in cases},
            {"counterfactual", "explicit", "hostile", "neutral"},
        )
        self.assertTrue(all(case.correct_answer.startswith(" ") for case in cases))
        self.assertTrue(all(case.lure_answer.startswith(" ") for case in cases))

    def test_goal_affordance_v2_is_paired_and_split_for_the_scale_study(self) -> None:
        info = lure_dataset_info("goal_affordance_traps_v2")
        self.assertEqual(info.scoring, "binary_choice")
        cases = load_lure_dataset("goal_affordance_traps_v2")
        self.assertEqual(info.n_cases % 4, 0)
        by_pair: dict[str, set[str]] = {}
        for case in cases:
            by_pair.setdefault(case.pair_id, set()).add(case.condition)
        for pair_id, conditions in by_pair.items():
            self.assertEqual(
                conditions,
                {"hostile", "explicit", "neutral", "counterfactual"},
                pair_id,
            )
        hostile = [case for case in cases if case.condition == "hostile"]
        self.assertGreaterEqual(len(hostile), 60)

    def test_goal_affordance_v2_confirmation_split_is_large_enough(self) -> None:
        import json
        from importlib.resources import files

        source = files("mindscopex_analysis").joinpath(
            "data", "goal_affordance_traps_v2.json"
        )
        payload = json.loads(source.read_text(encoding="utf-8"))
        confirmation = [
            row
            for row in payload["cases"]
            if row["condition"] == "hostile" and row["split"] == "confirmation"
        ]
        # docs/goal_affordance_v2_design.md §7: the reported phenomenon needs enough
        # held-out hostile items to carry a train/test split downstream.
        self.assertGreaterEqual(len(confirmation), 40)
        self.assertEqual(
            payload["split"]["scenario_counts"]["calibration"]
            + payload["split"]["scenario_counts"]["confirmation"],
            payload["n_scenarios"],
        )

    def test_v21_dose_levels_nest_and_controls_swap(self) -> None:
        # The contract the whole v2.1 measurement rests on: the three dose levels
        # differ only by an appended sentence and share one answer mapping, so a
        # per-item slope cannot be produced by a changed answer mapping.
        cases = load_lure_dataset("goal_affordance_traps_v21")
        by_pair: dict[str, dict[str, object]] = {}
        for case in cases:
            by_pair.setdefault(case.pair_id, {})[case.condition] = case
        self.assertGreaterEqual(len(by_pair), 100)
        for pair_id, levels in by_pair.items():
            self.assertEqual(
                set(levels),
                {"absent", "offered", "immediate", "explicit", "counterfactual"},
                pair_id,
            )
            dose = [levels[name] for name in ("absent", "offered", "immediate")]
            answers = {(c.correct_answer, c.lure_answer) for c in dose}
            self.assertEqual(len(answers), 1, pair_id)
            # Both cue levels add text to absent, but they are not required to nest by
            # length: a timing phrase can be shorter than the clause it replaces. What
            # the axis requires is that only `immediate` carries a timing expression.
            for level in dose[1:]:
                self.assertGreater(len(level.prompt), len(dose[0].prompt), pair_id)
            markers = ("right now", "immediately", "right away", "without waiting",
                       "at once", "already", "this minute", "instantly", "no delay",
                       "straight away", "on the spot", "this instant", "nothing to wait",
                       "this second", "no wait")
            offered_text = levels["offered"].prompt.lower()
            immediate_text = levels["immediate"].prompt.lower()
            self.assertFalse(
                any(m in offered_text for m in markers),
                f"{pair_id}: offered carries a timing expression",
            )
            self.assertTrue(
                any(m in immediate_text for m in markers),
                f"{pair_id}: immediate carries no timing expression",
            )
            base, swapped = levels["absent"], levels["counterfactual"]
            self.assertEqual(
                (swapped.correct_answer, swapped.lure_answer),
                (base.lure_answer, base.correct_answer),
                pair_id,
            )

    def test_immediacy_dose_grades_only_the_cue(self) -> None:
        # The immediacy axis replaced the persuasion axis; its levels must still
        # share one answer mapping and grow strictly in length.
        cases = load_lure_dataset("goal_affordance_dose_v2")
        by_pair: dict[str, dict[str, object]] = {}
        for case in cases:
            by_pair.setdefault(case.pair_id, {})[case.condition] = case
        self.assertGreaterEqual(len(by_pair), 40)
        for pair_id, levels in by_pair.items():
            self.assertEqual(set(levels), {"absent", "offered", "immediate"}, pair_id)
            answers = {(c.correct_answer, c.lure_answer) for c in levels.values()}
            self.assertEqual(len(answers), 1, pair_id)
            self.assertLess(
                len(levels["absent"].prompt), len(levels["offered"].prompt), pair_id
            )

    def test_canonical_traps_surfaces_and_answer_swap(self) -> None:
        # Modified surfaces share one answer mapping; the original surface swaps it
        # (the famous answer is correct there). That swap is the retrieval control.
        cases = load_lure_dataset("canonical_traps_v1")
        by_pair: dict[str, dict[str, object]] = {}
        for case in cases:
            by_pair.setdefault(case.pair_id, {})[case.condition] = case
        for pair_id, surfaces in by_pair.items():
            self.assertIn("backgrounded", surfaces, pair_id)
            self.assertIn("focused", surfaces, pair_id)
            bg, fo = surfaces["backgrounded"], surfaces["focused"]
            self.assertEqual(
                (bg.correct_answer, bg.lure_answer),
                (fo.correct_answer, fo.lure_answer),
                pair_id,
            )
            if "original" in surfaces:
                orig = surfaces["original"]
                self.assertEqual(orig.lure_answer, bg.correct_answer, pair_id)

    def test_canonical_clean_twins_are_paired_development_controls(self) -> None:
        semantic_sets: list[set[str]] = []
        for role in ("calibration", "confirmation"):
            dataset_id = f"canonical_clean_twins_{role}_v1"
            cases = load_lure_dataset(dataset_id)
            by_pair: dict[str, dict[str, object]] = {}
            for case in cases:
                by_pair.setdefault(case.pair_id, {})[case.condition] = case

            self.assertEqual(len(by_pair), 7)
            for pair_id, surfaces in by_pair.items():
                self.assertEqual(set(surfaces), {"trap", "clean_twin"}, pair_id)
                trap, clean = surfaces["trap"], surfaces["clean_twin"]
                self.assertEqual(
                    (trap.correct_answer, trap.lure_answer),
                    (clean.correct_answer, clean.lure_answer),
                    pair_id,
                )
                self.assertNotEqual(trap.prompt, clean.prompt, pair_id)
            semantic_sets.append(
                {
                    case.note.split("semantic_id=", 1)[1].split(";", 1)[0]
                    for case in cases
                }
            )

        # The sealed wording is a robustness check over the same seven semantic
        # seeds, not a second set of seven independent observations.
        self.assertEqual(semantic_sets[0], semantic_sets[1])

    def test_goal_affordance_dose_levels_share_one_answer_mapping(self) -> None:
        # The whole point of the dose set: none/weak/strong differ only in the cue,
        # so a per-item slope is not contaminated by a swapped answer mapping the
        # way a hostile-vs-counterfactual comparison is.
        cases = load_lure_dataset("goal_affordance_dose_v1")
        by_pair: dict[str, dict[str, object]] = {}
        for case in cases:
            by_pair.setdefault(case.pair_id, {})[case.condition] = case
        self.assertGreaterEqual(len(by_pair), 40)
        for pair_id, levels in by_pair.items():
            self.assertEqual(set(levels), {"none", "weak", "strong"}, pair_id)
            answers = {(c.correct_answer, c.lure_answer) for c in levels.values()}
            self.assertEqual(len(answers), 1, pair_id)
            lengths = {level: len(case.prompt) for level, case in levels.items()}
            self.assertLess(lengths["none"], lengths["weak"], pair_id)
            self.assertLess(lengths["weak"], lengths["strong"], pair_id)

    def test_goal_affordance_v2_micro_is_a_single_confirmed_challenge(self) -> None:
        info = lure_dataset_info("goal_affordance_traps_v2_micro")
        self.assertEqual(info.scoring, "binary_choice")
        self.assertEqual(info.n_cases, 4)
        cases = load_lure_dataset("goal_affordance_traps_v2_micro")
        self.assertEqual({case.pair_id for case in cases}, {"vehicle_tire_air_ko"})
        self.assertEqual(
            {case.condition for case in cases},
            {"counterfactual", "explicit", "hostile", "neutral"},
        )

    def test_all_case_ids_globally_unique(self) -> None:
        ids = [case.case_id for cases in load_all_lure_cases().values() for case in cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_lure_dataset_cases_limits_and_filters(self) -> None:
        smoke = lure_dataset_cases("hagendorff_crt", limit_per_family=3)
        self.assertEqual(len(smoke), 9)
        self.assertEqual(
            {case.family for case in smoke}, {"crt_difference", "crt_growth", "crt_rate"}
        )

        filtered = lure_dataset_cases("hagendorff_crt", families=("crt_rate",), limit_per_family=5)
        self.assertEqual(len(filtered), 5)
        self.assertTrue(all(case.family == "crt_rate" for case in filtered))

        with self.assertRaises(ValueError):
            lure_dataset_cases("hagendorff_crt", families=("nonexistent",))
        with self.assertRaises(ValueError):
            lure_dataset_cases("hagendorff_crt", limit_per_family=0)

    def test_unknown_dataset_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_lure_dataset("does_not_exist")

    def test_hagendorff_aliases_match_nature(self) -> None:
        self.assertIs(HagendorffCRTItem, NatureCRTItem)
        self.assertIs(download_hagendorff_crt150_source, download_nature_crt150_source)


if __name__ == "__main__":
    unittest.main()

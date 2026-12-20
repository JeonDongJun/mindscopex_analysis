from __future__ import annotations

import unittest

from mindscopex_analysis.expansion_targeting import (
    family_profiles,
    rank_targets,
    render_markdown,
)


def _rows(*specs: tuple[str, str, float, float]) -> list[dict[str, object]]:
    """(family, seed, backgrounded margin, focused margin) -> case rows."""

    rows: list[dict[str, object]] = []
    for family, seed, bg, focused in specs:
        for condition, margin in (("backgrounded", bg), ("focused", focused)):
            rows.append(
                {
                    "pair_id": seed,
                    "family": family,
                    "condition": condition,
                    "choice_margin": margin,
                }
            )
    return rows


class FamilyProfileTests(unittest.TestCase):
    def test_sensitivity_is_the_gap_between_the_two_edits(self) -> None:
        profile = family_profiles(_rows(("lily", "lily_two_days", 7.34, -4.59)))[0]

        self.assertAlmostEqual(profile["edit_sensitivity"], 11.93)
        self.assertAlmostEqual(profile["distance_to_boundary"], 7.34)
        self.assertTrue(profile["fires"])

    def test_a_meme_is_represented_by_its_seed_closest_to_the_boundary(self) -> None:
        # An extra edit has the best chance of crossing from the nearest seed.
        profile = family_profiles(
            _rows(
                ("months", "months_exact28_leap", 8.83, 0.59),
                ("months", "months_exact28_common", 5.13, 2.03),
            )
        )[0]

        self.assertEqual(profile["closest_seed"], "months_exact28_common")
        self.assertEqual(profile["n_seeds"], 2)

    def test_a_meme_with_edits_on_both_sides_is_marked_discordant(self) -> None:
        profile = family_profiles(
            _rows(
                ("lily", "lily_two_days", 7.34, -4.59),
                ("lily", "lily_half_of_half", -4.10, -6.10),
            )
        )[0]

        self.assertTrue(profile["already_discordant"])
        self.assertAlmostEqual(profile["observed_span"], 11.44)

    def test_seeds_missing_one_condition_are_skipped(self) -> None:
        rows = _rows(("a", "a_seed", 1.0, 2.0))
        rows = [r for r in rows if r["condition"] != "focused"]

        self.assertEqual(family_profiles(rows), [])


class RankTargetTests(unittest.TestCase):
    def _ranked(self, **kwargs: object) -> dict[str, str]:
        profiles = family_profiles(
            _rows(
                ("lily", "lily_two_days", 7.34, -4.59),
                ("lily", "lily_half_of_half", -4.10, -6.10),
                ("brick", "brick_kg", 0.09, -6.67),
                ("race", "race_third", 1.81, -1.91),
                ("hole", "hole_dug_out", 6.11, 0.23),
                ("widgets", "widgets_each", 3.87, 3.47),
            )
        )
        return {r["family"]: r["tier"] for r in rank_targets(profiles, **kwargs)}

    def test_a_meme_on_the_boundary_with_a_big_swing_is_top_priority(self) -> None:
        self.assertEqual(self._ranked()["brick"], "priority")

    def test_an_insensitive_meme_far_from_zero_is_unreachable(self) -> None:
        # widgets moves 0.4 nat across edit classes but sits 3.9 nat out.
        self.assertEqual(self._ranked()["widgets"], "unreachable")

    def test_a_swing_near_the_gap_is_borderline_not_discarded(self) -> None:
        # hole is 5.88 vs 6.11: the proxy is not precise enough to call it.
        self.assertEqual(self._ranked()["hole"], "borderline")

    def test_an_existing_discordant_pair_is_reported_as_have(self) -> None:
        self.assertEqual(self._ranked()["lily"], "have")

    def test_tiers_are_ordered_from_most_to_least_useful(self) -> None:
        profiles = family_profiles(
            _rows(
                ("brick", "brick_kg", 0.09, -6.67),
                ("widgets", "widgets_each", 3.87, 3.47),
                ("lily", "lily_a", 7.34, -4.59),
                ("lily", "lily_b", -4.10, -6.10),
            )
        )
        tiers = [row["tier"] for row in rank_targets(profiles)]

        self.assertEqual(tiers, ["have", "priority", "unreachable"])

    def test_ladder_rungs_grow_with_the_swing(self) -> None:
        profiles = family_profiles(_rows(("big", "b", 0.5, 8.83), ("small", "s", 0.5, 0.9)))
        rungs = {r["family"]: r["ladder_rungs"] for r in rank_targets(profiles)}

        self.assertGreater(rungs["big"], rungs["small"])
        self.assertEqual(rungs["small"], 1)

    def test_discounting_the_optimistic_proxy_demotes_memes(self) -> None:
        # race swings 3.72 across a 1.81 gap. Halving the swing leaves 1.86,
        # barely over the gap, so it drops from priority to merely reachable --
        # and hole, already borderline, falls out entirely.
        generous = self._ranked()
        strict = self._ranked(sensitivity_discount=0.5)

        self.assertEqual(generous["race"], "priority")
        self.assertEqual(strict["race"], "reachable")
        self.assertEqual(generous["hole"], "borderline")
        self.assertEqual(strict["hole"], "unreachable")

    def test_bad_parameters_are_rejected(self) -> None:
        profiles = family_profiles(_rows(("a", "a", 1.0, 2.0)))
        for kwargs in (
            {"sensitivity_discount": 0.0},
            {"sensitivity_discount": 1.5},
            {"reachable_ratio": 0.0},
            {"rung_spacing": 0.0},
        ):
            with self.assertRaises(ValueError):
                rank_targets(profiles, **kwargs)


class RenderTests(unittest.TestCase):
    def test_markdown_lists_every_meme_and_tier(self) -> None:
        profiles = family_profiles(
            _rows(("brick", "brick_kg", 0.09, -6.67), ("widgets", "widgets_each", 3.87, 3.47))
        )
        text = render_markdown(rank_targets(profiles))

        self.assertIn("brick", text)
        self.assertIn("widgets", text)
        self.assertIn("priority", text)
        self.assertIn("optimistic", text)


if __name__ == "__main__":
    unittest.main()

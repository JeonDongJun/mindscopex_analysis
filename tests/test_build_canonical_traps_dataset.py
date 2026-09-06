from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_canonical_traps_dataset",
    Path(__file__).resolve().parents[1] / "scripts" / "build_canonical_traps_dataset.py",
)
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)


def _item(seed: str, variant: str, famous: str) -> dict[str, object]:
    return {"seed_id": seed, "variant": variant, "famous_problem": famous}


def _valid_items() -> list[dict[str, object]]:
    """Two seeds on one meme sharing an original, plus a meme of its own."""

    return [
        _item("months_a", "original", "how many months have 28 days"),
        _item("months_a", "backgrounded", "how many months have 28 days"),
        _item("months_a", "focused", "how many months have 28 days"),
        _item("months_b", "backgrounded", "how many months have 28 days"),
        _item("months_b", "focused", "how many months have 28 days"),
        _item("brick_kg", "original", "a brick weighs 1 kg plus half a brick"),
        _item("brick_kg", "backgrounded", "a brick weighs 1 kg plus half a brick"),
        _item("brick_kg", "focused", "a brick weighs 1 kg plus half a brick"),
    ]


class ValidateSurfacesTests(unittest.TestCase):
    def test_accepts_a_set_that_shares_one_original_per_family(self) -> None:
        builder.validate_surfaces(_valid_items())

    def test_accepts_the_committed_source(self) -> None:
        # The gate must pass on the data actually in the repository, or it is a
        # gate nobody can run.
        source = builder.read_json(builder.SOURCE)
        builder.validate_surfaces(source["items"])

    def test_rejects_one_meme_spread_over_two_families(self) -> None:
        items = _valid_items()
        items.append(_item("biased_coin", "backgrounded", "fair coin after a streak"))
        items.append(_item("biased_coin", "focused", "fair coin after a streak"))
        items.append(_item("biased_coin", "original", "fair coin after a streak"))
        items.append(_item("coin_two_flips", "backgrounded", "fair coin after a streak"))
        items.append(_item("coin_two_flips", "focused", "fair coin after a streak"))

        with self.assertRaisesRegex(ValueError, "spread over several families"):
            builder.validate_surfaces(items)

    def test_rejects_one_family_covering_two_memes(self) -> None:
        items = _valid_items()
        items.append(_item("brick_wall", "original", "how many bricks in a wall"))
        items.append(_item("brick_wall", "backgrounded", "how many bricks in a wall"))
        items.append(_item("brick_wall", "focused", "how many bricks in a wall"))

        with self.assertRaisesRegex(ValueError, "several famous problems"):
            builder.validate_surfaces(items)

    def test_rejects_a_seed_missing_an_edited_surface(self) -> None:
        items = [item for item in _valid_items() if item["seed_id"] != "months_b"]
        items.append(_item("months_b", "backgrounded", "how many months have 28 days"))

        with self.assertRaisesRegex(ValueError, "missing an edited surface"):
            builder.validate_surfaces(items)

    def test_rejects_a_family_with_no_original(self) -> None:
        items = [
            item
            for item in _valid_items()
            if not (item["seed_id"] == "brick_kg" and item["variant"] == "original")
        ]

        with self.assertRaisesRegex(ValueError, "no original"):
            builder.validate_surfaces(items)

    def test_rejects_a_family_with_two_originals(self) -> None:
        items = _valid_items()
        items.append(_item("months_b", "original", "how many months have 28 days"))

        with self.assertRaisesRegex(ValueError, "more than one original"):
            builder.validate_surfaces(items)


class Qwen27bStatusTests(unittest.TestCase):
    def test_labels_by_backgrounded_margin(self) -> None:
        self.assertEqual(builder.qwen27b_status(5.52), "fires")
        self.assertEqual(builder.qwen27b_status(builder.QWEN_FIRES_NATS), "fires")
        self.assertEqual(builder.qwen27b_status(0.62), "weak")
        self.assertEqual(builder.qwen27b_status(0.0), "silent")
        self.assertEqual(builder.qwen27b_status(-4.75), "silent")
        self.assertEqual(builder.qwen27b_status(None), "unmeasured")


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = builder.build()

    def test_every_case_note_carries_the_qwen_label(self) -> None:
        for case in self.data["cases"]:
            self.assertIn("qwen27b_status=", case["note"])
            self.assertIn("qwen27b_bg_margin=", case["note"])

    def test_the_qwen_label_agrees_with_the_recorded_margin(self) -> None:
        import re

        for case in self.data["cases"]:
            status = re.search(r"qwen27b_status=([^;]+)", case["note"]).group(1)
            margin = re.search(r"qwen27b_bg_margin=([^;]*)", case["note"]).group(1)
            expected = builder.qwen27b_status(float(margin) if margin else None)
            self.assertEqual(status, expected, case["case_id"])

    def test_the_firing_pool_is_wider_than_the_frontier_pool(self) -> None:
        # The point of the second label: on 27B ten seeds fire, where the
        # frontier measurement names only three.
        by_qwen = self.data["seeds_by_qwen27b_status"]
        frontier_firing = set(self.data["seeds_by_status"]["validated_firing"])

        self.assertGreater(len(by_qwen["fires"]), len(frontier_firing))
        self.assertEqual(
            len(by_qwen["fires"]) + len(by_qwen["weak"]) + len(by_qwen["silent"]),
            self.data["n_seeds"],
        )

    def test_every_seed_lands_in_exactly_one_qwen_status(self) -> None:
        by_qwen = self.data["seeds_by_qwen27b_status"]
        seeds = [seed for group in by_qwen.values() for seed in group]

        self.assertEqual(len(seeds), len(set(seeds)))


if __name__ == "__main__":
    unittest.main()

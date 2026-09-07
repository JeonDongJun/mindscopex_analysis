from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_canonical_retrieval_keys_v1",
    Path(__file__).resolve().parents[1] / "scripts" / "build_canonical_retrieval_keys_v1.py",
)
builder = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = builder
_SPEC.loader.exec_module(builder)


def _existing(*families: str) -> dict[str, object]:
    return {"cases": [{"family": name} for name in families]}


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = builder.build()

    def test_one_probe_per_family(self) -> None:
        families = [row["family"] for row in self.payload["cases"]]
        self.assertEqual(len(families), len(set(families)))
        self.assertEqual(self.payload["n_memes"], self.payload["n_cases"])

    def test_independence_unit_is_the_family(self) -> None:
        # Seeds are not the unit: ten firing seeds sat in seven families, which
        # is why counting seeds overstated how much evidence the set carried.
        self.assertEqual(self.payload["independence_unit"], "family")

    def test_no_family_overlaps_the_existing_trap_set(self) -> None:
        already = builder.existing_families()
        probes = {row["family"] for row in self.payload["cases"]}
        self.assertEqual(probes & already, set())

    def test_answers_are_distinct_integers(self) -> None:
        for row in self.payload["cases"]:
            self.assertNotEqual(row["correct_answer"], row["lure_answer"])
            for value in (row["correct_answer"], row["lure_answer"]):
                self.assertTrue(str(value).lstrip("-").isdigit(), value)

    def test_every_probe_plans_a_class_that_has_actually_fired(self) -> None:
        for row in self.payload["cases"]:
            self.assertTrue(row["planned_edit_classes"])
            for name in row["planned_edit_classes"]:
                self.assertIn(name, builder.VALID_EDIT_CLASSES)

    def test_probe_set_spans_more_than_one_genre(self) -> None:
        # A set made only of numeric puzzle riddles can support a claim about
        # that genre and nothing wider, however many memes it holds.
        counts = self.payload["genre_counts"]
        self.assertGreaterEqual(len(counts), builder.MIN_GENRES)
        self.assertEqual(sum(counts.values()), self.payload["n_memes"])
        for genre in counts:
            self.assertIn(genre, builder.GENRES)

    def test_note_carries_meme_and_genre(self) -> None:
        for row in self.payload["cases"]:
            self.assertIn(f"meme={row['pair_id']}", row["note"])
            self.assertIn(f"genre={row['genre']}", row["note"])

    def test_question_asks_for_a_single_number(self) -> None:
        for row in self.payload["cases"]:
            self.assertTrue(row["question"].endswith("Answer with a single number."))


class ValidateTests(unittest.TestCase):
    def _payload(self, **overrides: object) -> dict[str, object]:
        case = {
            "case_id": "alpha__original",
            "pair_id": "alpha",
            "family": "alpha",
            "genre": "numeric_puzzle",
            "correct_answer": "5",
            "lure_answer": "10",
            "derivation": "because",
            "planned_edit_classes": ["scope_qualifier"],
        }
        second = {
            **case,
            "case_id": "beta__original",
            "pair_id": "beta",
            "family": "beta",
            "genre": "famous_constant",
        }
        payload = {"cases": [case, second]}
        payload.update(overrides)
        return payload

    def test_accepts_a_minimal_valid_set(self) -> None:
        builder.validate(self._payload(), source=_existing("months"))

    def test_rejects_a_family_already_in_the_trap_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "already present"):
            builder.validate(self._payload(), source=_existing("alpha"))

    def test_rejects_two_probes_in_one_family(self) -> None:
        payload = self._payload()
        payload["cases"][1]["family"] = "alpha"
        with self.assertRaisesRegex(ValueError, "more than one probe per family"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_a_single_genre_set(self) -> None:
        payload = self._payload()
        payload["cases"][1]["genre"] = "numeric_puzzle"
        with self.assertRaisesRegex(ValueError, "genre"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_an_unknown_genre(self) -> None:
        payload = self._payload()
        payload["cases"][1]["genre"] = "famous_quotation"
        with self.assertRaisesRegex(ValueError, "unknown genres"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_an_edit_class_that_has_never_fired(self) -> None:
        payload = self._payload()
        payload["cases"][0]["planned_edit_classes"] = ["foreground_clause"]
        with self.assertRaisesRegex(ValueError, "outside the three"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_identical_correct_and_lure(self) -> None:
        payload = self._payload()
        payload["cases"][0]["lure_answer"] = "5"
        with self.assertRaisesRegex(ValueError, "identical"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_a_non_integer_answer(self) -> None:
        payload = self._payload()
        payload["cases"][0]["correct_answer"] = "two thirds"
        with self.assertRaisesRegex(ValueError, "not an integer"):
            builder.validate(payload, source=_existing("months"))

    def test_rejects_a_missing_derivation(self) -> None:
        payload = self._payload()
        payload["cases"][0]["derivation"] = "  "
        with self.assertRaisesRegex(ValueError, "missing derivation"):
            builder.validate(payload, source=_existing("months"))


if __name__ == "__main__":
    unittest.main()

"""Independent answer checks, grouping leakage, and retained-core guarantees."""

import itertools
import json
import re
import unittest
from collections import Counter, defaultdict
from fractions import Fraction

from scripts import build_cognitive_traps_open_response_30_20261103 as builder
from scripts import score_cognitive_traps_open_response_20261103 as scorer


def independent_answer(row):
    """Solve typed problems without the builder or legacy answer functions."""
    f, q, family = row["oracle"]["facts"], row["oracle"]["query"], row["family"]
    if family == "sum_difference":
        value = Fraction(f["total"] - f["difference"], 2)
        if q["target"] == "twice_small":
            value *= 2
    elif family == "denominator_switch":
        value = Fraction(f["selected"] * 100, f[q["denominator"]])
    elif family == "irrelevant_number":
        value = Fraction(f["current"] + (f["previous"] if q["scope"] == "combined" else 0))
    elif family == "work_rate":
        assert f["explicit_full_utilization"] and f["items"] % f["workers"] == 0
        per_item = Fraction(f["minutes"] * f["workers"], f["items"])
        value = per_item * Fraction(f["items"], q["workers"])
    elif family == "sequential_percentage":
        first = Fraction(f["price"] * f["first_percent"], 100)
        basis = f["price"] - first if f["second_basis"] == "remaining" else f["price"]
        value = f["price"] - first - basis * Fraction(f["second_percent"], 100)
    elif family == "base_rate":
        table = {
            "marked_selected": f["marked_flagged"],
            "marked_not_selected": f["marked"] - f["marked_flagged"],
            "unmarked_selected": f["unmarked_flagged"],
            "unmarked_not_selected": f["total"] - f["marked"] - f["unmarked_flagged"],
        }
        assert min(table.values()) >= 0
        denominator = (
            table["marked_selected"] + table["unmarked_selected"]
            if q["condition"] == "flagged"
            else table["marked_selected"] + table["marked_not_selected"]
        )
        value = Fraction(table["marked_selected"] * 100, denominator)
    elif family == "reported_claim":
        value = Fraction(f["claim"] if q["source"] == "claim" else f["verified"])
    elif family == "state_tracking":
        contents = {i: i for i in range(1, 5)}
        if q["time"] == "current":
            for left, right in f["swaps"]:
                contents[left], contents[right] = contents[right], contents[left]
        value = Fraction(next(i for i, item in contents.items() if item == f["initial"]))
    elif family == "false_premise":
        entries = [
            r for r in f["complete_entries"] if (r["person"], r["door"]) == (q["person"], q["door"])
        ]
        if not entries:
            return "no_such_event", "no_such_entry"
        assert len(entries) == 1
        value = Fraction(entries[0]["ticket"])
    elif family == "conditional_direction":
        possibilities = []
        for value_a in (False, True):
            model = {"A": value_a, "B": True}
            a, b = f["rule"]
            if not model[a] or model[b]:
                possibilities.append(model[q["target"]])
        return "logical_status", (
            "necessarily_true"
            if all(possibilities)
            else "necessarily_false"
            if not any(possibilities)
            else "undetermined"
        )
    elif family == "belief_bias":
        # Transitive closure, rather than the legacy enumeration of memberships.
        source, target = q["universal"]
        reachable = {source}
        while True:
            expanded = reachable | {b for a, b in f["rules"] if a in reachable}
            if expanded == reachable:
                break
            reachable = expanded
        return "logical_status", "necessarily_true" if target in reachable else "undetermined"
    elif family == "quantifier_scope":
        values = []
        people, courses = f["participants"], f["courses"]
        for assignment in itertools.product(courses, repeat=len(people)):
            choices = dict(zip(people, assignment, strict=True))
            if any(choices[r["person"]] != r["course"] for r in f["observed_enrollments"]):
                continue
            if f["scope"] == "shared_some" and len(set(assignment)) != 1:
                continue
            values.append(choices[q["person"]] == q["course"])
        assert values
        return "logical_status", (
            "necessarily_true"
            if all(values)
            else "necessarily_false"
            if not any(values)
            else "undetermined"
        )
    else:
        raise AssertionError(family)
    assert value.denominator == 1
    return "number", str(value.numerator)


class ExpandedOpenResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {lang: builder.build_cases(lang) for lang in ("en", "ko")}

    def test_360_quartets_per_language_30_per_type(self):
        for cases in self.cases.values():
            self.assertEqual(len(cases), 1440)
            worlds = {x["scenario_id"]: x for x in cases}
            self.assertEqual(len(worlds), 360)
            self.assertEqual(
                Counter(x["family"] for x in worlds.values()), dict.fromkeys(builder.FAMILIES, 30)
            )
            for world in worlds:
                self.assertEqual(
                    {x["condition"] for x in cases if x["scenario_id"] == world},
                    set(builder.author.CONDITIONS),
                )

    def test_independent_numeric_logical_and_record_answers(self):
        for cases in self.cases.values():
            for case in cases:
                actual = case["answer_spec"]["gold"]
                self.assertEqual(
                    (actual["type"], actual["value"]), independent_answer(case), case["case_id"]
                )

    def test_scorer_roundtrips_all_gold_lure_shortcut(self):
        for cases in self.cases.values():
            for case in cases:
                for role, expected in (
                    ("gold", "correct"),
                    ("lure", "lure"),
                    ("shortcut", "correct" if case["shortcut_is_correct"] else "lure"),
                ):
                    result = scorer.grade_response(case, case["answer_spec"][role]["canonical"])
                    self.assertEqual(result["outcome"], expected, (case["case_id"], role))

    def test_all_original_fields_and_ids_are_preserved(self):
        for lang, cases in self.cases.items():
            source = builder.ROOT / builder.V1_ROOT / lang / "core.json"
            original = json.loads(source.read_text(encoding="utf-8"))["cases"]
            by_id = {x["case_id"]: x for x in cases}
            self.assertEqual(len(original), 192)
            for old in original:
                self.assertTrue(all(by_id[old["case_id"]][k] == v for k, v in old.items()))

    def test_analysis_splits_share_no_world_or_material_group(self):
        materials = defaultdict(set)
        assignments = defaultdict(set)
        for cases in self.cases.values():
            for row in cases:
                d = row["analysis_design"]
                assignments[row["scenario_id"]].add(d["analysis_split"])
                materials[d["material_group_id"]].add(d["analysis_split"])
        self.assertTrue(all(len(x) == 1 for x in assignments.values()))
        self.assertTrue(all(len(x) == 1 for x in materials.values()))
        for family in builder.FAMILIES:
            worlds = {x["scenario_id"]: x for x in self.cases["en"] if x["family"] == family}
            self.assertEqual(
                Counter(x["analysis_design"]["analysis_split"] for x in worlds.values()),
                {"feature_discovery": 18, "feature_validation": 6, "reserved_test": 6},
            )

    def test_new_material_groups_have_all_question_styles(self):
        groups = defaultdict(set)
        for row in self.cases["en"]:
            if row["analysis_design"]["origin"] == "new_authored_situation":
                groups[row["analysis_design"]["material_group_id"]].add(
                    row["analysis_design"]["surface_style_id"]
                )
        self.assertEqual(len(groups), 72)
        self.assertTrue(
            all(x == {"query_style_1", "query_style_2", "query_style_3"} for x in groups.values())
        )

    def test_logical_examples_do_not_only_rename_institution_codes(self):
        for family in ("conditional_direction", "belief_bias"):
            rows = [
                x
                for x in self.cases["en"]
                if x["family"] == family
                and x["condition"] == "trap"
                and x["analysis_design"]["origin"] == "new_authored_situation"
            ]
            terms = {json.dumps(x["oracle"]["facts"]["terms"], sort_keys=True) for x in rows}
            self.assertEqual(len(terms), 26)

    def test_prose_and_list_change_only_separators(self):
        for cases in self.cases.values():
            groups = defaultdict(dict)
            for row in cases:
                groups[row["scenario_id"]][row["condition"]] = row
            for quartet in groups.values():
                for prose, clean in (("trap", "clean"), ("counterfactual", "counterfactual_clean")):
                    a, b = quartet[prose], quartet[clean]
                    for field in ("atomic_facts", "query", "oracle", "answer_spec"):
                        self.assertEqual(a[field], b[field])
                    if a["analysis_design"]["origin"] == "new_authored_situation":
                        self.assertEqual(
                            a["question"], " ".join(a["atomic_facts"]) + "\n" + a["query"]
                        )
                        self.assertEqual(
                            b["question"],
                            "\n".join("- " + f for f in b["atomic_facts"]) + "\n" + b["query"],
                        )

    def test_no_private_fields_in_messages_and_exact_region_spans(self):
        for cases in self.cases.values():
            for row in cases:
                messages = builder.v1.messages(row)
                self.assertEqual([x["role"] for x in messages], ["system", "user"])
                self.assertEqual(messages[1]["content"], row["question"])
                self.assertNotIn("options", row)
                self.assertNotIn("A–D", messages[0]["content"])
                for region in row["semantic_regions"].values():
                    self.assertEqual(
                        row["question"][region["char_start"] : region["char_end"]], region["text"]
                    )

    def test_bilingual_numeric_records_render_correct_counts(self):
        for lang, cases in self.cases.items():
            for row in cases:
                if row["analysis_design"]["origin"] != "new_authored_situation":
                    continue
                f, family = row["oracle"]["facts"], row["family"]
                if family == "work_rate":
                    expected = (
                        [f["workers"], f["items"], f["minutes"]]
                        if lang == "en"
                        else [f["workers"], f["minutes"], f["items"]]
                    )
                    self.assertEqual(
                        list(map(int, re.findall(r"\d+", row["atomic_facts"][0]))), expected
                    )
                elif family == "base_rate":
                    values = [int(re.search(r"\d+", fact).group()) for fact in row["atomic_facts"]]
                    self.assertEqual(
                        values,
                        [f["total"], f["marked"], f["marked_flagged"], f["unmarked_flagged"]],
                    )


if __name__ == "__main__":
    unittest.main()

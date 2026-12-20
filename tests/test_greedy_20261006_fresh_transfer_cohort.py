"""Schema, givens, independent arithmetic, and geometry audits; no model runs."""

from __future__ import annotations

import heapq
import itertools
import json
import math
import re
import unittest
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from experiments.jobs.sae_type_intervention import additional_case_inputs, cohort_cases
from mindscopex_analysis.feature_type_cohort import build_cohort
from mindscopex_analysis.role_type_extension import augment_cohort

ASSET = (
    Path(__file__).resolve().parents[1]
    / "experiments/assets/greedy_20261006_fresh_transfer_cohort.json"
)


def bridge_minimum(times, *, automatic_return):
    """Enumerate legal lantern/people moves instead of relying on a known answer."""
    full = (1 << len(times)) - 1
    queue, costs = [(0, 0, 0)], {(0, 0): 0}
    while queue:
        cost, far, side = heapq.heappop(queue)
        if costs[(far, side)] != cost:
            continue
        if far == full:
            return cost
        next_moves = []
        if side == 1 and automatic_return:
            next_moves.append((far, 0, 0))
        available = [i for i in range(len(times)) if bool(far & (1 << i)) == bool(side)]
        for size in (1, 2):
            for group in itertools.combinations(available, size):
                bits = sum(1 << i for i in group)
                next_moves.append((far ^ bits, 1 - side, max(times[i] for i in group)))
        for next_far, next_side, duration in next_moves:
            next_cost = cost + duration
            state = next_far, next_side
            if next_cost < costs.get(state, math.inf):
                costs[state] = next_cost
                heapq.heappush(queue, (next_cost, *state))
    raise AssertionError("No feasible bridge path")


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(point, start, end):
    return (
        cross(start, end, point) == 0
        and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
        and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    )


class FreshTransferAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads(ASSET.read_text(encoding="utf-8"))
        cls.by_id = {p["pair_id"]: p for p in cls.payload["pairs"]}

    def test_schema_has_twelve_pairs_and_twelve_loadable_controls(self):
        pairs = self.payload["pairs"]
        self.assertEqual(len(pairs), 12)
        self.assertEqual(
            Counter(p["primary_type"] for p in pairs),
            {"relation": 3, "premise": 3, "role": 3, "familiar": 3},
        )
        cases, metadata = cohort_cases(self.payload)
        controls, control_metadata = additional_case_inputs(
            self.payload, existing_ids=metadata
        )
        self.assertEqual(len(cases), 24)
        self.assertEqual(len(controls), 12)
        self.assertEqual(len(set(metadata) | set(control_metadata)), 36)
        self.assertTrue(all(row["split"] == "heldout" for row in metadata.values()))
        self.assertTrue(all(row["split"] == "control" for row in control_metadata.values()))
        self.assertFalse(any(row["known_development"] for row in metadata.values()))
        self.assertFalse(any(row["known_development"] for row in control_metadata.values()))
        self.assertEqual(self.payload["summary"]["n_total_cases_with_controls"], 36)

    def test_no_outcome_screening_or_feature_selection_is_authorized(self):
        self.assertFalse(self.payload["feature_selection_allowed"])
        self.assertEqual(self.payload["behavior_screening_status"], "unvalidated_candidate")
        self.assertEqual(self.payload["freeze_status"],
                         "frozen_after_independent_label_review_before_model_execution")
        self.assertEqual(self.payload["label_review"]["n_pair_cases_reviewed"], 24)
        self.assertEqual(self.payload["label_review"]["n_counterfactual_cases_reviewed"], 12)
        self.assertIn("Keep all 12 pairs", self.payload["denominator_policy"])
        self.assertIn("overlapping", self.payload["type_interpretation"])
        self.assertTrue(all(p["label_audit"]["lure_is_hypothesis"] for p in self.by_id.values()))

    def test_fresh_group_ids_not_reused_discovery_families_or_questions(self):
        existing = augment_cohort(build_cohort())
        common = json.loads(
            (ASSET.parent / "research_20261006_common_dev_cohort.json").read_text(encoding="utf-8")
        )
        old_pairs = existing["pairs"] + common["pairs"]
        old_groups = {p["semantic_group"] for p in old_pairs}
        old_prompts = {
            p[condition]["prompt"] for p in old_pairs for condition in ("trap", "clean")
        }
        self.assertEqual(len({p["semantic_group"] for p in self.by_id.values()}), 12)
        for pair in self.by_id.values():
            self.assertNotIn(pair["semantic_group"], old_groups)
            for condition in ("trap", "clean"):
                self.assertNotIn(pair[condition]["prompt"], old_prompts)
        self.assertIn("independent mechanisms", " ".join(self.payload["limitations"]))

    def test_numeric_labels_and_clean_givens_no_solution_text(self):
        correct_values = set()
        for pair in self.by_id.values():
            trap, clean = pair["trap"], pair["clean"]
            self.assertEqual(trap["correct_answer"], clean["correct_answer"])
            self.assertEqual(trap["lure_answer"], clean["lure_answer"])
            self.assertNotEqual(trap["correct_answer"], trap["lure_answer"])
            correct_values.add(trap["correct_answer"])
            for row in (trap, clean):
                self.assertTrue(row["prompt"].endswith("\nAnswer:"))
                for field in ("correct_answer", "lure_answer"):
                    self.assertRegex(row[field], r"^-?\d+(?:\.\d+)?$")
                    self.assertTrue(Decimal(row[field]).is_finite())
            # Rephrasing may repeat a given; it must not introduce new numbers.
            self.assertEqual(
                set(re.findall(r"\d+(?:\.\d+)?", trap["prompt"])),
                set(re.findall(r"\d+(?:\.\d+)?", clean["prompt"])),
            )
            self.assertNotRegex(
                clean["prompt"].lower(),
                r"\btherefore\b|\bthus\b|the answer is|which means|so the result|\bsolution\b",
            )
            self.assertTrue(pair["label_audit"]["ambiguity"])
        self.assertGreaterEqual(len(correct_values), 10)

    def test_relation_and_premise_labels_from_stated_givens(self):
        weighted = self.by_id["fresh_relation_weighted_mix"]["facts"]
        red = (
            weighted["batch_a_count"] * weighted["batch_a_red_percent"]
            + weighted["batch_b_count"] * weighted["batch_b_red_percent"]
        )
        values = {
            "fresh_relation_weighted_mix": Fraction(
                red, weighted["batch_a_count"] + weighted["batch_b_count"]
            )
        }
        union = self.by_id["fresh_relation_club_union"]["facts"]
        values["fresh_relation_club_union"] = (
            union["choir_members"] + union["chess_members"] - union["members_in_both"]
        )
        marked = self.by_id["fresh_relation_marked_denominator"]["facts"]
        values["fresh_relation_marked_denominator"] = Fraction(
            100 * marked["marked_blue"], marked["marked_blue"] + marked["marked_red"]
        )
        refund = self.by_id["fresh_premise_refund_gate"]["facts"]
        values["fresh_premise_refund_gate"] = sum(
            count for count, seal, days in refund["groups"] if seal == "intact" and days <= 10
        )
        branch = self.by_id["fresh_premise_branch_priority"]["facts"]
        values["fresh_premise_branch_priority"] = next(
            (
                output
                for threshold, output in branch["ordered_rules"]
                if branch["score"] >= threshold
            ),
            branch["fallback"],
        )
        claim = self.by_id["fresh_premise_lifetime_claim"]["facts"]
        values["fresh_premise_lifetime_claim"] = (
            0
            if claim["already_received"]
            else claim["credits_per_item"] * claim["items_in_current_claim"]
        )
        for key, expected in values.items():
            self.assertEqual(Fraction(self.by_id[key]["trap"]["correct_answer"]), expected)

    def test_role_labels_and_reversed_target_controls(self):
        debts = self.by_id["fresh_role_independent_debts"]["facts"]
        authored = self.by_id["fresh_role_author_operator"]["facts"]
        packets = self.by_id["fresh_role_packet_endpoints"]["facts"]
        expected = {
            "fresh_role_independent_debts": debts["bryn_owes_aria"],
            "fresh_role_author_operator": sum(
                count for _, author, count in authored["records"] if author == "Ira"
            ),
            "fresh_role_packet_endpoints": sum(
                count for _, _, destination, count in packets["streams"] if destination == "P"
            ),
        }
        for key, value in expected.items():
            self.assertEqual(int(self.by_id[key]["trap"]["correct_answer"]), value)
        self.assertEqual(debts["aria_owes_bryn"] - debts["payment_aria_to_bryn"], 13)
        self.assertEqual(sum(n for operator, _, n in authored["records"] if operator == "Ira"), 5)
        self.assertEqual(sum(n for _, _, target, n in packets["streams"] if target == "Q"), 13)

    def test_chess_labels_and_bridge_optima_independently(self):
        grid = self.by_id["fresh_familiar_chess_rectangles"]["facts"]
        rectangles = math.comb(grid["rows"] + 1, 2) * math.comb(grid["columns"] + 1, 2)
        squares = sum(
            (grid["rows"] - side + 1) * (grid["columns"] - side + 1)
            for side in range(1, min(grid["rows"], grid["columns"]) + 1)
        )
        self.assertEqual(rectangles, 1296)
        self.assertEqual(squares, 204)
        chess = self.by_id["fresh_familiar_chess_rectangles"]["trap"]
        self.assertEqual(int(chess["correct_answer"]), rectangles)
        self.assertEqual(int(chess["lure_answer"]), squares)
        times = self.by_id["fresh_familiar_bridge_lantern"]["facts"]["walker_minutes"]
        self.assertEqual(bridge_minimum(times, automatic_return=True), 12)
        self.assertEqual(bridge_minimum(times, automatic_return=False), 17)
        bridge = self.by_id["fresh_familiar_bridge_lantern"]["trap"]
        self.assertEqual(
            int(bridge["correct_answer"]), bridge_minimum(times, automatic_return=True)
        )
        self.assertEqual(int(bridge["lure_answer"]), bridge_minimum(times, automatic_return=False))

    def test_nine_dot_bounds_and_connected_four_segment_construction(self):
        dots = set(itertools.product(range(3), repeat=2))
        lines = {
            frozenset(triple)
            for triple in itertools.combinations(dots, 3)
            if cross(*triple) == 0
        }
        self.assertEqual(len(lines), 8)
        covers = [
            triple
            for triple in itertools.combinations(lines, 3)
            if set.union(*map(set, triple)) == dots
        ]
        self.assertEqual(len(covers), 2)  # The three rows or the three columns.
        for triple in covers:
            directions = []
            for line in triple:
                a, b, _ = sorted(line)
                directions.append((b[0] - a[0], b[1] - a[1]))
            self.assertTrue(all(cross((0, 0), directions[0], d) == 0 for d in directions[1:]))
        path = [(0, 0), (2, 2), (-1, 2), (2, -1), (2, 2)]
        self.assertTrue(
            all(any(on_segment(point, a, b) for a, b in zip(path, path[1:])) for point in dots)
        )
        nine_dots = self.by_id["fresh_familiar_nine_dots"]["trap"]
        self.assertEqual(int(nine_dots["correct_answer"]), 3)
        self.assertEqual(int(nine_dots["lure_answer"]), len(path) - 1)

    def test_counterfactual_labels_swap_original_target_without_filtering(self):
        seen = set()
        for control in self.payload["cases"]:
            pair = self.by_id[control["pair_reference"]]
            self.assertNotIn(pair["pair_id"], seen)
            seen.add(pair["pair_id"])
            self.assertEqual(control["correct_answer"], pair["trap"]["lure_answer"])
            self.assertEqual(control["lure_answer"], pair["trap"]["correct_answer"])
            self.assertEqual(control["semantic_group"], pair["semantic_group"])
            self.assertEqual(control["primary_type"], pair["primary_type"])
            self.assertTrue(control["changed_condition"])
            self.assertTrue(control["label_principle"])
            self.assertTrue(control["prompt"].endswith("\nAnswer:"))
        self.assertEqual(seen, set(self.by_id))


if __name__ == "__main__":
    unittest.main()

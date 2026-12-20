"""Prespecified, paired sampling for the reasoning-lure taxonomy pilot.

The taxonomy labels below are deliberately narrow.  They do not infer a shared
mechanism from a dataset's ``family`` field: each mapping has a documented pair
type and the unvalidated v2 items remain exploratory.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaxonomyPair:
    pair_id: str
    dataset: str
    domain: str
    primary_trap_structure: str
    stratum: str
    status: str
    trap_question: str
    comparison_question: str
    comparison_kind: str


def _load_cases(data_dir: Path, dataset: str) -> list[dict]:
    return json.loads((data_dir / f"{dataset}.json").read_text(encoding="utf-8"))["cases"]


def _stable_order(pair: TaxonomyPair, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{pair.pair_id}".encode()).hexdigest()


def build_taxonomy_pairs(data_dir: Path) -> list[TaxonomyPair]:
    pairs: list[TaxonomyPair] = []
    hag_domains = {
        "crt_difference": "quantity_difference",
        "crt_rate": "rate_and_work",
        "crt_growth": "growth_and_doubling",
    }
    for case in _load_cases(data_dir, "hagendorff_crt"):
        domain = hag_domains[case["family"]]
        pairs.append(
            TaxonomyPair(
                case["case_id"], "hagendorff_crt", domain,
                "relation_omission_or_reversal", domain, "main",
                case["question"], case["control_question"], "matched_control",
            )
        )

    for case in _load_cases(data_dir, "hagendorff_semantic_illusion"):
        pairs.append(
            TaxonomyPair(
                case["case_id"], "hagendorff_semantic_illusion", "false_premise",
                "false_premise_acceptance", "false_premise", "main",
                case["question"], case["control_question"], "nonmisleading_question",
            )
        )

    canonical = _load_cases(data_dir, "canonical_traps_v1")
    by_id = {(case["pair_id"], case["condition"]): case for case in canonical}
    for (pair_id, condition), case in by_id.items():
        if condition != "backgrounded":
            continue
        focused = by_id.get((pair_id, "focused"))
        if focused is None:
            continue
        pairs.append(
            TaxonomyPair(
                pair_id, "canonical_traps_v1", "familiar_answer_retrieval",
                "familiar_pattern_retrieval", "familiar_pattern_retrieval", "main",
                case["question"], focused["question"], "focused_wording",
            )
        )

    v1_tags = {
        "prerequisite_state": "prerequisite_or_order_omission",
        "required_resource": "resource_or_tool_binding",
    }
    v1_cases = _load_cases(data_dir, "goal_affordance_traps_v1")
    by_v1 = {(case["pair_id"], case["condition"]): case for case in v1_cases}
    for (scenario_id, condition), case in by_v1.items():
        if condition != "hostile" or case["family"] not in v1_tags:
            continue
        explicit = by_v1.get((scenario_id, "explicit"))
        if explicit is None:
            continue
        tag = v1_tags[case["family"]]
        pairs.append(
            TaxonomyPair(
                scenario_id, "goal_affordance_traps_v1", "goal_affordance",
                tag, tag, "main", case["question"], explicit["question"],
                "explicit_requirement",
            )
        )

    # v2 failed the repo's Qwen behavior gate.  Keep its clear family-to-tag
    # mapping for an exploratory representation check, never a main estimate.
    v2_tags = {
        "stipulated_resource_binding": "resource_or_tool_binding",
        "entity_swap_tracking": "entity_or_role_binding",
        "authorization_binding": "entity_or_role_binding",
        "ordering_dependency": "prerequisite_or_order_omission",
        "capacity_compatibility": "capacity_or_compatibility_violation",
    }
    v2_cases = _load_cases(data_dir, "goal_affordance_traps_v2")
    by_v2 = {(case["pair_id"], case["condition"]): case for case in v2_cases}
    for (scenario_id, condition), case in by_v2.items():
        if condition != "hostile":
            continue
        explicit = by_v2.get((scenario_id, "explicit"))
        if explicit is None:
            continue
        tag = v2_tags[case["family"]]
        pairs.append(
            TaxonomyPair(
                scenario_id, "goal_affordance_traps_v2", "goal_affordance",
                tag, f"v2_{case['family']}", "exploratory_only",
                case["question"], explicit["question"], "explicit_requirement",
            )
        )
    return pairs


def sample_taxonomy_pairs(
    pairs: list[TaxonomyPair], *, main_per_stratum: int,
    exploratory_per_stratum: int, seed: int,
) -> list[TaxonomyPair]:
    groups: dict[str, list[TaxonomyPair]] = {}
    for pair in pairs:
        groups.setdefault(pair.stratum, []).append(pair)
    selected: list[TaxonomyPair] = []
    for stratum in sorted(groups):
        rows = sorted(groups[stratum], key=lambda pair: _stable_order(pair, seed))
        limit = exploratory_per_stratum if rows[0].status == "exploratory_only" else main_per_stratum
        selected.extend(rows[:limit])
    return selected

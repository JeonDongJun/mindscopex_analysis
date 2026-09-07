"""Screen matched trap/clean pairs with protocol-aligned choice margins."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def _rows_by_case(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            raise ValueError("choice-margin row is missing case_id")
        if case_id in indexed:
            raise ValueError(f"duplicate choice-margin row: {case_id}")
        indexed[case_id] = row
    return indexed


def screen_choice_twins(
    dataset: Mapping[str, Any],
    margin_rows: Sequence[Mapping[str, Any]],
    *,
    margin_threshold: float = 0.5,
    max_token_delta: int = 4,
    min_token_ratio: float = 0.9,
    max_token_ratio: float = 1.1,
) -> dict[str, Any]:
    """Apply frozen choice-margin and input-length gates to every matched pair."""

    if margin_threshold < 0:
        raise ValueError("margin_threshold must be non-negative")
    if max_token_delta < 0:
        raise ValueError("max_token_delta must be non-negative")
    if min_token_ratio <= 0 or min_token_ratio > max_token_ratio:
        raise ValueError("token-ratio bounds are invalid")

    raw_cases = dataset.get("cases")
    if not isinstance(raw_cases, list):
        raise TypeError("dataset cases must be a list")
    by_pair: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for case in raw_cases:
        if not isinstance(case, Mapping):
            raise TypeError("dataset case must be an object")
        by_pair[str(case.get("pair_id") or "")].append(case)

    indexed = _rows_by_case(margin_rows)
    results: list[dict[str, Any]] = []
    for pair_id, cases in by_pair.items():
        by_condition = {str(case.get("condition")): case for case in cases}
        if set(by_condition) != {"trap", "clean"}:
            raise ValueError(f"{pair_id}: expected trap and clean cases")
        trap_case = by_condition["trap"]
        clean_case = by_condition["clean"]
        trap_id = str(trap_case["case_id"])
        clean_id = str(clean_case["case_id"])
        raw_retrieval_margin = trap_case.get("retrieval_choice_margin")
        retrieval_margin = (
            None if raw_retrieval_margin in (None, "") else float(raw_retrieval_margin)
        )
        raw_rank = trap_case.get("rank_within_family")
        family_rank = None if raw_rank in (None, "") else int(raw_rank)
        trap_row = indexed.get(trap_id)
        clean_row = indexed.get(clean_id)

        reasons: list[str] = []
        if trap_row is None or clean_row is None:
            if trap_row is None:
                reasons.append("missing_trap_margin")
            if clean_row is None:
                reasons.append("missing_clean_margin")
            results.append(
                {
                    "pair_id": pair_id,
                    "semantic_id": trap_case.get("semantic_id", pair_id),
                    "family": trap_case.get("family", ""),
                    "genre": trap_case.get("genre", ""),
                    "analysis_role": trap_case.get("analysis_role", ""),
                    "rank_within_family": family_rank,
                    "trap_case_id": trap_id,
                    "clean_case_id": clean_id,
                    "retrieval_margin": retrieval_margin,
                    "trap_margin": None,
                    "clean_margin": None,
                    "trap_input_tokens": None,
                    "clean_input_tokens": None,
                    "absolute_token_delta": None,
                    "token_ratio": None,
                    "margin_gate": False,
                    "token_gate": False,
                    "selected": False,
                    "reasons": reasons,
                }
            )
            continue

        trap_margin = float(trap_row["choice_margin"])
        clean_margin = float(clean_row["choice_margin"])
        trap_tokens = int(trap_row["input_tokens"])
        clean_tokens = int(clean_row["input_tokens"])
        if clean_tokens <= 0 or trap_tokens <= 0:
            raise ValueError(f"{pair_id}: input token counts must be positive")
        delta = abs(trap_tokens - clean_tokens)
        ratio = trap_tokens / clean_tokens
        margin_gate = (
            trap_margin >= margin_threshold and clean_margin <= -margin_threshold
        )
        token_gate = (
            delta <= max_token_delta and min_token_ratio <= ratio <= max_token_ratio
        )
        if trap_margin < margin_threshold:
            reasons.append("trap_margin_below_gate")
        if clean_margin > -margin_threshold:
            reasons.append("clean_margin_above_gate")
        if not token_gate:
            reasons.append("input_token_comparability_failed")

        results.append(
            {
                "pair_id": pair_id,
                "semantic_id": trap_case.get("semantic_id", pair_id),
                "family": trap_case.get("family", ""),
                "genre": trap_case.get("genre", ""),
                "analysis_role": trap_case.get("analysis_role", ""),
                "rank_within_family": family_rank,
                "trap_case_id": trap_id,
                "clean_case_id": clean_id,
                "retrieval_margin": retrieval_margin,
                "trap_margin": trap_margin,
                "clean_margin": clean_margin,
                "trap_input_tokens": trap_tokens,
                "clean_input_tokens": clean_tokens,
                "absolute_token_delta": delta,
                "token_ratio": ratio,
                "margin_gate": margin_gate,
                "token_gate": token_gate,
                "selected": margin_gate and token_gate,
                "reasons": reasons,
            }
        )

    selected = [row for row in results if row["selected"]]
    families = list(dict.fromkeys(str(row["family"]) for row in results))
    selected_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        selected_by_family[str(row["family"])].append(row)
    family_winners: list[dict[str, Any]] = []
    for family in families:
        candidates = selected_by_family.get(family, [])
        if not candidates:
            continue
        winner = min(
            candidates,
            key=lambda row: (
                row["rank_within_family"]
                if row["rank_within_family"] is not None
                else 0,
                str(row["semantic_id"]),
            ),
        )
        family_winners.append(
            {
                "family": family,
                "semantic_id": winner["semantic_id"],
                "rank_within_family": winner["rank_within_family"],
                "trap_case_id": winner["trap_case_id"],
                "clean_case_id": winner["clean_case_id"],
            }
        )
    return {
        "dataset_id": dataset.get("dataset_id", ""),
        "thresholds": {
            "trap_minimum": margin_threshold,
            "clean_maximum": -margin_threshold,
            "maximum_absolute_token_delta": max_token_delta,
            "minimum_token_ratio": min_token_ratio,
            "maximum_token_ratio": max_token_ratio,
        },
        "n_pairs": len(results),
        "n_selected": len(selected),
        "n_primary_selected": sum(row["analysis_role"] == "primary" for row in selected),
        "n_families": len(families),
        "n_selected_families": len(family_winners),
        "selected_families": [row["family"] for row in family_winners],
        "family_winners": family_winners,
        "selected_semantic_ids": [row["semantic_id"] for row in selected],
        "selected_case_ids": [
            case_id
            for row in selected
            for case_id in (row["trap_case_id"], row["clean_case_id"])
        ],
        "pairs": results,
    }


def render_choice_twin_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact human-readable screening report."""

    lines = [
        f"# Choice-twin screen: {report['dataset_id']}",
        "",
        f"- selected: **{report['n_selected']}/{report['n_pairs']}** independent families",
        f"- primary selected: **{report['n_primary_selected']}**",
        "",
        "| semantic id | role | retrieval | trap | clean | tokens | selected | reasons |",
        "|---|---|---:|---:|---:|---:|:---:|---|",
    ]
    if report.get("n_families") != report.get("n_pairs"):
        lines[2] = f"- selected pairs: **{report['n_selected']}/{report['n_pairs']}**"
        lines.insert(
            3,
            f"- selected families: **{report['n_selected_families']}/{report['n_families']}**",
        )
    for row in report["pairs"]:
        retrieval = (
            "—" if row["retrieval_margin"] is None else f"{row['retrieval_margin']:+.3f}"
        )
        trap = "—" if row["trap_margin"] is None else f"{row['trap_margin']:+.3f}"
        clean = "—" if row["clean_margin"] is None else f"{row['clean_margin']:+.3f}"
        if row["absolute_token_delta"] is None:
            tokens = "—"
        else:
            tokens = f"Δ{row['absolute_token_delta']}, r={row['token_ratio']:.3f}"
        reasons = ", ".join(row["reasons"]) or "—"
        lines.append(
            f"| {row['semantic_id']} | {row['analysis_role']} | {retrieval} | {trap} | "
            f"{clean} | {tokens} | {'yes' if row['selected'] else 'no'} | {reasons} |"
        )
    return "\n".join(lines) + "\n"


__all__ = ["render_choice_twin_markdown", "screen_choice_twins"]

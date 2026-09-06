"""Outcome-gated cohorts for reasoning-lure experiments.

The dataset condition name is deliberately not treated as a behavioral label.
Instead, each surface is classified from paired thinking-off/thinking-on choices
and its teacher-forced lure-minus-correct margin.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

PRIMARY_COHORTS = ("rescue", "persistent", "clean", "boundary")


def _as_dict(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return value


def _as_list(value: Any, *, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON list")
    return value


def _model_scale(model: str) -> str:
    matches = re.findall(r"\d+b(?:[-_]?a\d+b)?", model.lower())
    return re.sub(r"[^a-z0-9]", "", matches[-1]) if matches else model


def _select_model(pair_rows: list[dict[str, Any]], requested: str | None) -> str:
    models = sorted({str(row.get("model") or "unknown") for row in pair_rows})
    if requested is not None:
        if requested not in models:
            raise ValueError(f"model {requested!r} not found; available models: {models}")
        return requested
    if len(models) != 1:
        raise ValueError(f"--model is required when the report has {len(models)} models: {models}")
    return models[0]


def _select_margin_model(
    margins: dict[str, Any], model: str, requested: str | None
) -> tuple[str, dict[str, Any]]:
    if requested is not None:
        selected = requested
    else:
        inferred = _model_scale(model)
        selected = inferred if inferred in margins else ""
        if not selected and len(margins) == 1:
            selected = next(iter(margins))
    if not selected or selected not in margins:
        raise ValueError(
            f"margin model could not be inferred for {model!r}; available keys: {sorted(margins)}"
        )
    payload = _as_dict(margins[selected], name=f"margins[{selected!r}]")
    return selected, payload


def _fraction(counts: Counter[str], label: str, total: int) -> float:
    return counts[label] / total if total else 0.0


def _quality_fraction(rows: list[dict[str, Any]], key: str) -> tuple[int, int, float | None]:
    observed = [row[key] for row in rows if isinstance(row.get(key), bool)]
    positive = sum(observed)
    return len(observed), positive, positive / len(observed) if observed else None


def _behavior_class(row: dict[str, Any], *, min_trials: int, min_behavior_fraction: float) -> str:
    if row["n_trials"] < min_trials:
        return "boundary"
    if (
        row["off_lure_fraction"] >= min_behavior_fraction
        and row["on_correct_fraction"] >= min_behavior_fraction
    ):
        return "rescue"
    if (
        row["off_lure_fraction"] >= min_behavior_fraction
        and row["on_lure_fraction"] >= min_behavior_fraction
    ):
        return "persistent"
    if (
        row["off_correct_fraction"] >= min_behavior_fraction
        and row["on_correct_fraction"] >= min_behavior_fraction
    ):
        return "clean"
    return "boundary"


def _classify_primary(
    *,
    n_trials: int,
    off_lure: float,
    off_correct: float,
    on_lure: float,
    on_correct: float,
    margin: float | None,
    min_trials: int,
    min_behavior_fraction: float,
    margin_threshold: float,
) -> tuple[str, list[str]]:
    if n_trials < min_trials:
        return "boundary", ["insufficient_trials"]
    if margin is None:
        return "boundary", ["missing_margin"]
    if (
        off_lure >= min_behavior_fraction
        and on_correct >= min_behavior_fraction
        and margin >= margin_threshold
    ):
        return "rescue", []
    if (
        off_lure >= min_behavior_fraction
        and on_lure >= min_behavior_fraction
        and margin >= margin_threshold
    ):
        return "persistent", []
    if (
        off_correct >= min_behavior_fraction
        and on_correct >= min_behavior_fraction
        and margin <= -margin_threshold
    ):
        return "clean", []

    reasons: list[str] = []
    stable_behavior = (
        max(off_lure, off_correct) >= min_behavior_fraction
        and max(on_lure, on_correct) >= min_behavior_fraction
    )
    if not stable_behavior:
        reasons.append("unstable_or_non_binary_behavior")
    if off_lure >= min_behavior_fraction and margin < margin_threshold:
        reasons.append("off_lure_but_margin_not_positive")
    if off_correct >= min_behavior_fraction and margin > -margin_threshold:
        reasons.append("off_correct_but_margin_not_negative")
    if not reasons:
        reasons.append("unsupported_transition")
    return "boundary", reasons


def _case_index(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = _as_list(dataset.get("cases"), name="dataset.cases")
    output: dict[str, dict[str, Any]] = {}
    for index, value in enumerate(rows):
        row = _as_dict(value, name=f"dataset.cases[{index}]")
        case_id = str(row.get("case_id") or "")
        if not case_id:
            raise ValueError(f"dataset.cases[{index}] is missing case_id")
        if case_id in output:
            raise ValueError(f"duplicate case_id in dataset: {case_id}")
        output[case_id] = row
    return output


def _surface_record(
    case: dict[str, Any],
    rows: list[dict[str, Any]],
    margin: float | None,
    *,
    primary_conditions: set[str],
    min_trials: int,
    min_behavior_fraction: float,
    margin_threshold: float,
) -> dict[str, Any]:
    off_counts = Counter(str(row.get("off_label") or "other") for row in rows)
    on_counts = Counter(str(row.get("on_label") or "other") for row in rows)
    n_trials = len(rows)
    off_lure = _fraction(off_counts, "lure", n_trials)
    off_correct = _fraction(off_counts, "correct", n_trials)
    on_lure = _fraction(on_counts, "lure", n_trials)
    on_correct = _fraction(on_counts, "correct", n_trials)
    completion_n, completion_count, completion_rate = _quality_fraction(
        rows, "on_thinking_completed"
    )
    capped_n, capped_count, capped_rate = _quality_fraction(rows, "on_hit_max_tokens")
    condition = str(case.get("condition") or "unknown")

    if condition in primary_conditions:
        cohort, reasons = _classify_primary(
            n_trials=n_trials,
            off_lure=off_lure,
            off_correct=off_correct,
            on_lure=on_lure,
            on_correct=on_correct,
            margin=margin,
            min_trials=min_trials,
            min_behavior_fraction=min_behavior_fraction,
            margin_threshold=margin_threshold,
        )
    else:
        cohort, reasons = "control", []

    return {
        "case_id": str(case["case_id"]),
        "pair_id": str(case.get("pair_id") or case["case_id"]),
        "family": str(case.get("family") or "unknown"),
        "condition": condition,
        "cohort": cohort,
        "boundary_reasons": reasons,
        "n_trials": n_trials,
        "off_counts": dict(sorted(off_counts.items())),
        "on_counts": dict(sorted(on_counts.items())),
        "off_lure_fraction": off_lure,
        "off_correct_fraction": off_correct,
        "on_lure_fraction": on_lure,
        "on_correct_fraction": on_correct,
        "lure_minus_correct_margin": margin,
        "thinking_completion_observed_n": completion_n,
        "thinking_completed": completion_count,
        "thinking_completion_rate": completion_rate,
        "thinking_hit_max_observed_n": capped_n,
        "thinking_hit_max": capped_count,
        "thinking_hit_max_rate": capped_rate,
    }


def _strict_switches(
    records: list[dict[str, Any]],
    *,
    trap_condition: str,
    resolved_condition: str,
    min_behavior_fraction: float,
    margin_threshold: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        grouped[row["pair_id"]][row["condition"]] = row

    switches: list[dict[str, Any]] = []
    for pair_id, surfaces in sorted(grouped.items()):
        trap = surfaces.get(trap_condition)
        resolved = surfaces.get(resolved_condition)
        if trap is None or resolved is None:
            continue
        trap_margin = trap["lure_minus_correct_margin"]
        resolved_margin = resolved["lure_minus_correct_margin"]
        if trap_margin is None or resolved_margin is None:
            continue
        if not (
            trap["off_lure_fraction"] >= min_behavior_fraction
            and trap_margin >= margin_threshold
            and resolved["off_correct_fraction"] >= min_behavior_fraction
            and resolved_margin <= -margin_threshold
        ):
            continue
        switches.append(
            {
                "pair_id": pair_id,
                "family": trap["family"],
                "trap_case_id": trap["case_id"],
                "resolved_case_id": resolved["case_id"],
                "trap_margin": trap_margin,
                "resolved_margin": resolved_margin,
            }
        )
    return switches


def _behavior_switches(
    records: list[dict[str, Any]],
    *,
    trap_condition: str,
    resolved_condition: str,
    min_behavior_fraction: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        grouped[row["pair_id"]][row["condition"]] = row

    switches: list[dict[str, Any]] = []
    for pair_id, surfaces in sorted(grouped.items()):
        trap = surfaces.get(trap_condition)
        resolved = surfaces.get(resolved_condition)
        if trap is None or resolved is None:
            continue
        if not (
            trap["off_lure_fraction"] >= min_behavior_fraction
            and resolved["off_correct_fraction"] >= min_behavior_fraction
        ):
            continue
        switches.append(
            {
                "pair_id": pair_id,
                "family": trap["family"],
                "trap_case_id": trap["case_id"],
                "resolved_case_id": resolved["case_id"],
                "trap_on_correct_fraction": trap["on_correct_fraction"],
                "trap_margin": trap["lure_minus_correct_margin"],
                "resolved_margin": resolved["lure_minus_correct_margin"],
            }
        )
    return switches


def _unique_count(rows: list[dict[str, Any]], key: str) -> int:
    return len({str(row[key]) for row in rows})


def screen_reasoning_cohorts(
    dataset: dict[str, Any],
    reasoning_report: dict[str, Any],
    margin_report: dict[str, Any],
    *,
    model: str | None = None,
    margin_model: str | None = None,
    primary_conditions: tuple[str, ...] = ("backgrounded", "focused"),
    trap_condition: str = "backgrounded",
    resolved_condition: str = "focused",
    margin_threshold: float = 0.5,
    min_behavior_fraction: float = 2 / 3,
    min_trials: int = 1,
    localization_switch_target: int = 10,
    sae_positive_target: int = 25,
    sae_negative_target: int = 25,
    sae_family_target: int = 12,
) -> dict[str, Any]:
    """Classify surfaces and report whether causal/SAE gates have enough data."""

    if margin_threshold < 0:
        raise ValueError("margin_threshold must be non-negative")
    if not 0 < min_behavior_fraction <= 1:
        raise ValueError("min_behavior_fraction must be in (0, 1]")
    if min_trials < 1:
        raise ValueError("min_trials must be at least 1")
    if trap_condition == resolved_condition:
        raise ValueError("trap_condition and resolved_condition must differ")

    cases = _case_index(_as_dict(dataset, name="dataset"))
    pair_section = _as_dict(
        reasoning_report.get("paired_off_to_on"), name="reasoning_report.paired_off_to_on"
    )
    raw_pairs = _as_list(pair_section.get("pairs"), name="paired_off_to_on.pairs")
    pair_rows = [
        _as_dict(row, name=f"paired_off_to_on.pairs[{index}]")
        for index, row in enumerate(raw_pairs)
    ]
    selected_model = _select_model(pair_rows, model)

    margins = _as_dict(margin_report.get("margins"), name="margin_report.margins")
    selected_margin_model, margin_payload = _select_margin_model(
        margins, selected_model, margin_model
    )
    per_seed = _as_dict(margin_payload.get("per_seed"), name="margin model per_seed")

    rows_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unknown_case_ids: set[str] = set()
    for row in pair_rows:
        if str(row.get("model") or "unknown") != selected_model:
            continue
        case_id = str(row.get("case_id") or "")
        if case_id not in cases:
            unknown_case_ids.add(case_id)
            continue
        expected = cases[case_id]
        for report_key, dataset_key in (
            ("pair_id", "pair_id"),
            ("family", "family"),
            ("condition", "condition"),
        ):
            observed = row.get(report_key)
            wanted = expected.get(dataset_key)
            if observed is not None and wanted is not None and str(observed) != str(wanted):
                raise ValueError(
                    f"metadata mismatch for {case_id}: report {report_key}={observed!r}, "
                    f"dataset {dataset_key}={wanted!r}"
                )
        rows_by_case[case_id].append(row)
    if unknown_case_ids:
        raise ValueError(f"reasoning report contains unknown case_ids: {sorted(unknown_case_ids)}")

    primary_set = set(primary_conditions)
    records: list[dict[str, Any]] = []
    for case_id, case in cases.items():
        pair_id = str(case.get("pair_id") or case_id)
        condition = str(case.get("condition") or "unknown")
        seed_margins = per_seed.get(pair_id, {})
        margin_value = seed_margins.get(condition) if isinstance(seed_margins, dict) else None
        margin = float(margin_value) if margin_value is not None else None
        records.append(
            _surface_record(
                case,
                rows_by_case.get(case_id, []),
                margin,
                primary_conditions=primary_set,
                min_trials=min_trials,
                min_behavior_fraction=min_behavior_fraction,
                margin_threshold=margin_threshold,
            )
        )

    cohorts = {
        cohort: [row for row in records if row["cohort"] == cohort] for cohort in PRIMARY_COHORTS
    }
    controls = [row for row in records if row["cohort"] == "control"]
    stable_originals = [
        row
        for row in controls
        if row["condition"] == "original"
        and row["n_trials"] >= min_trials
        and row["off_correct_fraction"] >= min_behavior_fraction
        and row["on_correct_fraction"] >= min_behavior_fraction
        and row["lure_minus_correct_margin"] is not None
        and row["lure_minus_correct_margin"] <= -margin_threshold
    ]
    switches = _strict_switches(
        records,
        trap_condition=trap_condition,
        resolved_condition=resolved_condition,
        min_behavior_fraction=min_behavior_fraction,
        margin_threshold=margin_threshold,
    )
    behavior_switches = _behavior_switches(
        records,
        trap_condition=trap_condition,
        resolved_condition=resolved_condition,
        min_behavior_fraction=min_behavior_fraction,
    )
    strict_switch_ids = {row["pair_id"] for row in switches}
    strict_reasoning_switches = [
        row
        for row in behavior_switches
        if row["pair_id"] in strict_switch_ids
        and row["trap_on_correct_fraction"] >= min_behavior_fraction
    ]

    cohort_summary = {
        name: {
            "surfaces": len(rows),
            "seeds": _unique_count(rows, "pair_id"),
            "families": _unique_count(rows, "family"),
        }
        for name, rows in cohorts.items()
    }
    primary_records = [row for row in records if row["condition"] in primary_set]
    behavior_rows = {
        name: [
            row
            for row in primary_records
            if _behavior_class(
                row,
                min_trials=min_trials,
                min_behavior_fraction=min_behavior_fraction,
            )
            == name
        ]
        for name in PRIMARY_COHORTS
    }
    behavior_summary = {
        name: {
            "surfaces": len(rows),
            "seeds": _unique_count(rows, "pair_id"),
            "families": _unique_count(rows, "family"),
        }
        for name, rows in behavior_rows.items()
    }
    rescue = cohort_summary["rescue"]
    clean = cohort_summary["clean"]
    rescue_rows = cohorts["rescue"]
    rescue_quality = {
        "paired_trials": sum(row["n_trials"] for row in rescue_rows),
        "thinking_completion_observed_n": sum(
            row["thinking_completion_observed_n"] for row in rescue_rows
        ),
        "thinking_completed": sum(row["thinking_completed"] for row in rescue_rows),
        "thinking_hit_max_observed_n": sum(
            row["thinking_hit_max_observed_n"] for row in rescue_rows
        ),
        "thinking_hit_max": sum(row["thinking_hit_max"] for row in rescue_rows),
    }
    localization_ready = len(switches) >= localization_switch_target
    sae_ready = (
        rescue["seeds"] >= sae_positive_target
        and clean["seeds"] >= sae_negative_target
        and rescue["families"] >= sae_family_target
    )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "dataset_id": str(dataset.get("dataset_id") or "unknown"),
        "model": selected_model,
        "margin_model": selected_margin_model,
        "rules": {
            "primary_conditions": list(primary_conditions),
            "trap_condition": trap_condition,
            "resolved_condition": resolved_condition,
            "margin_definition": "logprob(lure) - logprob(correct)",
            "margin_threshold_inclusive": margin_threshold,
            "min_behavior_fraction_inclusive": min_behavior_fraction,
            "min_paired_trials": min_trials,
            "rescue": "off lure, on correct, positive margin",
            "persistent": "off lure, on lure, positive margin",
            "clean": "off correct, on correct, negative margin",
            "boundary": "missing, unstable, or behavior-margin-discordant",
        },
        "summary": {
            "dataset_surfaces": len(records),
            "primary_surfaces": sum(len(rows) for rows in cohorts.values()),
            "behavior_only": behavior_summary,
            "cohorts": cohort_summary,
            "rescue_reasoning_quality": rescue_quality,
            "stable_original_controls": {
                "surfaces": len(stable_originals),
                "seeds": _unique_count(stable_originals, "pair_id"),
                "families": _unique_count(stable_originals, "family"),
            },
            "behavior_surface_switches": len(behavior_switches),
            "strict_surface_switches": len(switches),
            "strict_reasoning_switches": len(strict_reasoning_switches),
        },
        "readiness": {
            "causal_localization": {
                "ready": localization_ready,
                "observed_strict_switches": len(switches),
                "target_strict_switches": localization_switch_target,
            },
            "sae_feature_search": {
                "ready": sae_ready,
                "observed_rescue_seeds": rescue["seeds"],
                "target_rescue_seeds": sae_positive_target,
                "observed_clean_seeds": clean["seeds"],
                "target_clean_seeds": sae_negative_target,
                "observed_rescue_families": rescue["families"],
                "target_rescue_families": sae_family_target,
            },
            "next_action": (
                "freeze this dataset as exploratory development data; generate and screen "
                "independent minimal pairs until the strict-switch gate passes"
                if not localization_ready
                else "run whole-residual layer-by-token causal localization before SAE search"
            ),
        },
        "cohorts": cohorts,
        "stable_original_controls": stable_originals,
        "behavior_surface_switches": behavior_switches,
        "strict_surface_switches": switches,
        "strict_reasoning_switches": strict_reasoning_switches,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise, human-readable audit next to the full JSON artifact."""

    summary = report["summary"]
    behavior = summary["behavior_only"]
    cohorts = summary["cohorts"]
    quality = summary["rescue_reasoning_quality"]
    causal = report["readiness"]["causal_localization"]
    sae = report["readiness"]["sae_feature_search"]
    lines = [
        "# 행동 기준 CRT 코호트 선별 결과",
        "",
        f"- 데이터셋: `{report['dataset_id']}`",
        f"- 모델: `{report['model']}`",
        f"- 기준: 행동 일치율 ≥ {report['rules']['min_behavior_fraction_inclusive']:.2f}, "
        f"|margin| ≥ {report['rules']['margin_threshold_inclusive']:.2f} nat",
        "- 아래 표는 행동과 margin 부호가 모두 맞는 문항만 센 결과",
        "",
        "## 코호트",
        "",
        "| 분류 | surface | 독립 seed | family | 뜻 |",
        "|---|---:|---:|---:|---|",
    ]
    meanings = {
        "rescue": "reasoning off 함정 → on 정답",
        "persistent": "reasoning을 켜도 함정 유지",
        "clean": "두 모드 모두 정답",
        "boundary": "행동·margin 불일치 또는 불안정",
    }
    for name in PRIMARY_COHORTS:
        row = cohorts[name]
        lines.append(
            f"| {name} | {row['surfaces']} | {row['seeds']} | {row['families']} | "
            f"{meanings[name]} |"
        )

    lines.extend(
        [
            "",
            "행동만 보면 modified 46개는 "
            f"rescue {behavior['rescue']['surfaces']}, "
            f"persistent {behavior['persistent']['surfaces']}, "
            f"clean {behavior['clean']['surfaces']}, "
            f"boundary {behavior['boundary']['surfaces']}개다.",
            "",
            f"- 안정적인 원본 통제: {summary['stable_original_controls']['surfaces']} surfaces",
            f"- 행동만 일치하는 backgrounded→focused 전환쌍: "
            f"{summary['behavior_surface_switches']}개",
            f"- 엄격한 backgrounded→focused 전환쌍: {summary['strict_surface_switches']}개",
            f"- 그중 backgrounded가 reasoning으로 회복되는 쌍: "
            f"{summary['strict_reasoning_switches']}개",
            f"- rescue reasoning 자연 종료: {quality['thinking_completed']}/"
            f"{quality['thinking_completion_observed_n']}; 토큰 상한 도달: "
            f"{quality['thinking_hit_max']}/{quality['thinking_hit_max_observed_n']}",
            "",
            "## 게이트",
            "",
            f"- 원인 위치 탐색: **{'통과' if causal['ready'] else '보류'}** "
            f"({causal['observed_strict_switches']}/"
            f"{causal['target_strict_switches']} 엄격 전환쌍; "
            f"reasoning 회복까지 겹치는 것은 {summary['strict_reasoning_switches']}개)",
            f"- SAE feature 검색: **{'통과' if sae['ready'] else '보류'}** "
            f"(rescue {sae['observed_rescue_seeds']}/{sae['target_rescue_seeds']} seeds, "
            f"clean {sae['observed_clean_seeds']}/{sae['target_clean_seeds']} seeds, "
            f"family {sae['observed_rescue_families']}/{sae['target_rescue_families']})",
            "",
            "## 엄격한 전환쌍",
            "",
        ]
    )
    switches = report["strict_surface_switches"]
    if switches:
        for row in switches:
            lines.append(
                f"- `{row['pair_id']}`: {row['trap_margin']:+.3f} → "
                f"{row['resolved_margin']:+.3f} nat"
            )
    else:
        lines.append("- 없음")
    lines.extend(
        [
            "",
            "## 다음 행동",
            "",
            "현재 v1은 탐색용으로 동결한다. 새 문항 수보다 실제 행동이 바뀌는 독립 "
            "전환쌍을 먼저 늘리고, 10쌍을 확보한 뒤 전체 residual의 층×토큰 위치를 "
            "패칭한다. 그 게이트를 통과하기 전에는 SAE feature를 다시 선택하지 않는다.",
            "",
        ]
    )
    return "\n".join(lines)

"""Screen paired trap/clean-twin cases for SAE feature-discovery experiments.

The pre-registered endpoint uses total answer log-probability margins, with
mean-token margin signs as a required length-normalisation check. Dataset
``analysis_role`` values (primary versus sensitivity seeds) remain separate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from statistics import mean, median
from typing import Any

Row = Mapping[str, Any]


def _as_nonempty_text(value: Any, *, field: str, context: str) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"{context}: missing {field}")
    return text


def _as_optional_float(value: Any, *, field: str, context: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid {field}={value!r}") from exc
    if not isfinite(result):
        raise ValueError(f"{context}: non-finite {field}={value!r}")
    return result


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _response_mode(row: Row) -> str | None:
    enabled = row.get("enable_thinking")
    if isinstance(enabled, bool):
        return "thinking" if enabled else "non_thinking"
    mode = str(row.get("mode", "")).strip().lower().replace("-", "_")
    if mode in {"thinking", "reasoning"}:
        return "thinking"
    if mode in {"non_thinking", "nothinking", "no_thinking", "direct"}:
        return "non_thinking"
    return None


def _normalise_response_rows(
    rows: Sequence[Row] | None,
    *,
    expected_mode: str,
) -> list[dict[str, Any]]:
    if rows is None:
        return []
    normalised: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"response row {index}: expected an object")
        mode = _response_mode(row)
        if mode is not None and mode != expected_mode:
            continue
        copied = dict(row)
        copied["_source_index"] = index
        normalised.append(copied)
    return normalised


def _resolve_model_id(
    no_thinking_rows: Sequence[Row],
    thinking_rows: Sequence[Row],
    requested_model_id: str | None,
) -> str | None:
    model_ids = {
        str(row["model_id"]).strip()
        for row in [*no_thinking_rows, *thinking_rows]
        if row.get("model_id") is not None and str(row["model_id"]).strip()
    }
    if requested_model_id is not None:
        requested_model_id = requested_model_id.strip()
        if not requested_model_id:
            raise ValueError("model_id must not be blank")
        return requested_model_id
    if len(model_ids) > 1:
        choices = ", ".join(sorted(model_ids))
        raise ValueError(f"multiple model_id values found ({choices}); pass model_id explicitly")
    return next(iter(model_ids), None)


def _filter_model(rows: Sequence[Row], model_id: str | None) -> list[dict[str, Any]]:
    if model_id is None:
        return [dict(row) for row in rows]
    return [dict(row) for row in rows if str(row.get("model_id", "")).strip() == model_id]


def _validate_thresholds(
    *,
    margin_threshold: float,
    behavior_threshold: float,
    thinking_threshold: float,
    max_token_delta: int,
    min_token_ratio: float,
    max_token_ratio: float,
) -> None:
    if margin_threshold < 0:
        raise ValueError("margin_threshold must be non-negative")
    for name, value in (
        ("behavior_threshold", behavior_threshold),
        ("thinking_threshold", thinking_threshold),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if max_token_delta < 0:
        raise ValueError("max_token_delta must be non-negative")
    if min_token_ratio <= 0 or max_token_ratio <= 0:
        raise ValueError("token ratios must be positive")
    if min_token_ratio > max_token_ratio:
        raise ValueError("min_token_ratio must not exceed max_token_ratio")


def _index_dataset(
    dataset: Mapping[str, Any],
    *,
    trap_condition: str,
    clean_condition: str,
) -> tuple[list[dict[str, Any]], set[str]]:
    cases = dataset.get("cases")
    if not isinstance(cases, list):
        raise ValueError("dataset: 'cases' must be a list")

    seen_case_ids: set[str] = set()
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    pair_order: list[str] = []
    for index, raw_case in enumerate(cases):
        if not isinstance(raw_case, Mapping):
            raise ValueError(f"dataset case {index}: expected an object")
        context = f"dataset case {index}"
        case = dict(raw_case)
        case_id = _as_nonempty_text(case.get("case_id"), field="case_id", context=context)
        if case_id in seen_case_ids:
            raise ValueError(f"dataset: duplicate case_id {case_id!r}")
        seen_case_ids.add(case_id)

        condition = _as_nonempty_text(case.get("condition"), field="condition", context=context)
        if condition not in {trap_condition, clean_condition}:
            continue
        pair_id = _as_nonempty_text(case.get("pair_id"), field="pair_id", context=context)
        if pair_id not in grouped:
            grouped[pair_id] = {}
            pair_order.append(pair_id)
        if condition in grouped[pair_id]:
            raise ValueError(f"pair {pair_id!r}: duplicate condition {condition!r}")
        grouped[pair_id][condition] = case

    pairs: list[dict[str, Any]] = []
    for pair_id in pair_order:
        surfaces = grouped[pair_id]
        missing = [name for name in (trap_condition, clean_condition) if name not in surfaces]
        if missing:
            raise ValueError(f"pair {pair_id!r}: missing condition(s) {', '.join(missing)}")
        trap = surfaces[trap_condition]
        clean = surfaces[clean_condition]
        for field in (
            "semantic_id",
            "family",
            "correct_answer",
            "lure_answer",
            "analysis_role",
        ):
            trap_value = _as_nonempty_text(
                trap.get(field), field=field, context=f"pair {pair_id!r} trap"
            )
            clean_value = _as_nonempty_text(
                clean.get(field), field=field, context=f"pair {pair_id!r} clean"
            )
            if trap_value != clean_value:
                raise ValueError(
                    f"pair {pair_id!r}: {field} differs between trap and clean surfaces"
                )
        analysis_role = str(trap["analysis_role"]).strip()
        if analysis_role not in {"primary", "sensitivity"}:
            raise ValueError(f"pair {pair_id!r}: analysis_role must be 'primary' or 'sensitivity'")
        pairs.append(
            {
                "pair_id": pair_id,
                "semantic_id": str(trap["semantic_id"]).strip(),
                "family": str(trap["family"]).strip(),
                "analysis_role": analysis_role,
                "trap": trap,
                "clean": clean,
            }
        )
    if not pairs:
        raise ValueError(
            f"dataset: no pairs with conditions {trap_condition!r} and {clean_condition!r}"
        )
    return pairs, seen_case_ids


def _index_phenomenon(rows: Iterable[Row]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"phenomenon row {index}: expected an object")
        context = f"phenomenon row {index}"
        case_id = _as_nonempty_text(row.get("case_id"), field="case_id", context=context)
        if case_id in indexed:
            raise ValueError(f"phenomenon: duplicate case_id {case_id!r}")
        indexed[case_id] = {
            "case_id": case_id,
            "family": None if row.get("family") is None else str(row.get("family")).strip(),
            "baseline_margin": _as_optional_float(
                row.get("baseline_margin"), field="baseline_margin", context=context
            ),
            "baseline_mean_margin": _as_optional_float(
                row.get("baseline_mean_margin"),
                field="baseline_mean_margin",
                context=context,
            ),
        }
    return indexed, set(indexed)


def _index_responses(rows: Sequence[Row]) -> dict[str, list[dict[str, Any]]]:
    indexed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_runs: set[tuple[str, str, int, str | None]] = set()
    for row in rows:
        case_id = str(row.get("case_id", "")).strip()
        if not case_id:
            continue
        seed = _as_optional_int(row.get("seed"))
        model_id = str(row.get("model_id", "")).strip()
        if seed is not None:
            key = (case_id, model_id, seed, _response_mode(row))
            if key in seen_runs:
                raise ValueError(
                    "duplicate response for "
                    f"case_id={case_id!r}, model_id={model_id!r}, seed={seed}"
                )
            seen_runs.add(key)
        indexed[case_id].append(dict(row))
    return dict(indexed)


def _label_summary(rows: Sequence[Row], target_label: str, threshold: float) -> dict[str, Any]:
    labels = []
    for row in rows:
        label = row.get("evaluation_label")
        if label is None or not str(label).strip():
            label = row.get("answer_label", "")
        labels.append(str(label).strip().lower())
    counts = Counter(labels)
    total = len(rows)
    target_count = counts[target_label]
    fraction = target_count / total if total else None
    return {
        "n": total,
        "counts": dict(sorted(counts.items())),
        "target_label": target_label,
        "target_count": target_count,
        "target_fraction": fraction,
        "threshold": threshold,
        "pass": fraction is not None and fraction >= threshold,
    }


def _token_values(rows: Sequence[Row]) -> list[int]:
    values: list[int] = []
    for row in rows:
        value = _as_optional_int(row.get("input_tokens"))
        if value is not None and value > 0:
            values.append(value)
    return values


def _token_gate(
    trap_case_id: str,
    clean_case_id: str,
    no_thinking_by_case: Mapping[str, Sequence[Row]],
    thinking_by_case: Mapping[str, Sequence[Row]],
    *,
    max_delta: int,
    min_ratio: float,
    max_ratio: float,
) -> dict[str, Any]:
    source = None
    trap_values: list[int] = []
    clean_values: list[int] = []
    for candidate_source, indexed in (
        ("non_thinking", no_thinking_by_case),
        ("thinking", thinking_by_case),
    ):
        candidate_trap = _token_values(indexed.get(trap_case_id, []))
        candidate_clean = _token_values(indexed.get(clean_case_id, []))
        if candidate_trap and candidate_clean:
            source = candidate_source
            trap_values = candidate_trap
            clean_values = candidate_clean
            break

    if source is None:
        return {
            "observed": False,
            "pass": None,
            "source": None,
            "trap_input_tokens": None,
            "clean_input_tokens": None,
            "absolute_delta": None,
            "ratio": None,
            "max_delta": max_delta,
            "min_ratio": min_ratio,
            "max_ratio": max_ratio,
        }

    trap_tokens = float(median(trap_values))
    clean_tokens = float(median(clean_values))
    delta = abs(trap_tokens - clean_tokens)
    ratio = trap_tokens / clean_tokens
    passed = delta <= max_delta and min_ratio <= ratio <= max_ratio
    return {
        "observed": True,
        "pass": passed,
        "source": source,
        "trap_input_tokens": trap_tokens,
        "clean_input_tokens": clean_tokens,
        "trap_values": sorted(set(trap_values)),
        "clean_values": sorted(set(clean_values)),
        "absolute_delta": delta,
        "ratio": ratio,
        "max_delta": max_delta,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
    }


def _thinking_quality(rows: Sequence[Row]) -> dict[str, Any]:
    hit_max_values = [
        row["hit_max_tokens"] for row in rows if isinstance(row.get("hit_max_tokens"), bool)
    ]
    completed_values = [
        row["thinking_completed"] for row in rows if isinstance(row.get("thinking_completed"), bool)
    ]
    reasoning_tokens = [
        value
        for row in rows
        if (value := _as_optional_int(row.get("reasoning_tokens"))) is not None
    ]
    protocol_values = [
        row["thinking_protocol_ok"]
        for row in rows
        if isinstance(row.get("thinking_protocol_ok"), bool)
    ]
    format_values = [
        row["final_answer_format_ok"]
        for row in rows
        if isinstance(row.get("final_answer_format_ok"), bool)
    ]
    return {
        "n": len(rows),
        "cap_observed": len(hit_max_values),
        "hit_max_tokens": sum(hit_max_values),
        "hit_max_rate": sum(hit_max_values) / len(hit_max_values) if hit_max_values else None,
        "completion_observed": len(completed_values),
        "completed": sum(completed_values),
        "incomplete": len(completed_values) - sum(completed_values),
        "completion_rate": sum(completed_values) / len(completed_values)
        if completed_values
        else None,
        "reasoning_tokens_observed": len(reasoning_tokens),
        "reasoning_tokens_mean": mean(reasoning_tokens) if reasoning_tokens else None,
        "reasoning_tokens_median": median(reasoning_tokens) if reasoning_tokens else None,
        "reasoning_tokens_max": max(reasoning_tokens, default=None),
        "protocol_observed": len(protocol_values),
        "protocol_failures": protocol_values.count(False),
        "format_observed": len(format_values),
        "format_failures": format_values.count(False),
    }


def _thinking_gate(rows: Sequence[Row], threshold: float, supplied: bool) -> dict[str, Any]:
    if not supplied:
        return {
            "observed": False,
            "pass": None,
            "correctness": None,
            "quality": _thinking_quality([]),
        }
    correctness = _label_summary(rows, "correct", threshold)
    return {
        "observed": bool(rows),
        "pass": correctness["pass"] if rows else False,
        "correctness": correctness,
        "quality": _thinking_quality(rows),
    }


def screen_clean_twin_candidates(
    dataset: Mapping[str, Any],
    phenomenon_rows: Iterable[Row],
    no_thinking_rows: Sequence[Row] | None = None,
    thinking_rows: Sequence[Row] | None = None,
    *,
    trap_condition: str = "trap",
    clean_condition: str = "clean_twin",
    margin_threshold: float = 0.5,
    behavior_threshold: float = 2 / 3,
    thinking_threshold: float = 2 / 3,
    max_token_delta: int = 4,
    min_token_ratio: float = 0.9,
    max_token_ratio: float = 1.1,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Apply pre-registered trap/clean-twin screening gates.

    Missing optional response inputs do not fail a pair.  Once an optional
    input is supplied, however, missing case responses fail that input's gate.
    Thinking correctness is reported as a downstream validation endpoint and
    does not alter the margin/behavior screening selection.
    """

    if not isinstance(dataset, Mapping):
        raise ValueError("dataset must be an object")
    _validate_thresholds(
        margin_threshold=margin_threshold,
        behavior_threshold=behavior_threshold,
        thinking_threshold=thinking_threshold,
        max_token_delta=max_token_delta,
        min_token_ratio=min_token_ratio,
        max_token_ratio=max_token_ratio,
    )
    trap_condition = _as_nonempty_text(
        trap_condition, field="trap_condition", context="configuration"
    )
    clean_condition = _as_nonempty_text(
        clean_condition, field="clean_condition", context="configuration"
    )
    if trap_condition == clean_condition:
        raise ValueError("trap_condition and clean_condition must differ")

    pairs, dataset_case_ids = _index_dataset(
        dataset, trap_condition=trap_condition, clean_condition=clean_condition
    )
    margins_by_case, margin_case_ids = _index_phenomenon(phenomenon_rows)

    behavior_supplied = no_thinking_rows is not None
    thinking_supplied = thinking_rows is not None
    raw_no_thinking = _normalise_response_rows(no_thinking_rows, expected_mode="non_thinking")
    raw_thinking = _normalise_response_rows(thinking_rows, expected_mode="thinking")
    selected_model_id = _resolve_model_id(raw_no_thinking, raw_thinking, model_id)
    filtered_no_thinking = _filter_model(raw_no_thinking, selected_model_id)
    filtered_thinking = _filter_model(raw_thinking, selected_model_id)
    no_thinking_by_case = _index_responses(filtered_no_thinking)
    thinking_by_case = _index_responses(filtered_thinking)

    pair_results: list[dict[str, Any]] = []
    all_trap_thinking_rows: list[dict[str, Any]] = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        trap_case_id = str(pair["trap"]["case_id"]).strip()
        clean_case_id = str(pair["clean"]["case_id"]).strip()
        trap_margin = margins_by_case.get(trap_case_id)
        clean_margin = margins_by_case.get(clean_case_id)
        trap_total = None if trap_margin is None else trap_margin["baseline_margin"]
        clean_total = None if clean_margin is None else clean_margin["baseline_margin"]
        trap_mean = None if trap_margin is None else trap_margin["baseline_mean_margin"]
        clean_mean = None if clean_margin is None else clean_margin["baseline_mean_margin"]

        total_observed = trap_total is not None and clean_total is not None
        mean_observed = trap_mean is not None and clean_mean is not None
        total_pass = bool(
            total_observed and trap_total >= margin_threshold and clean_total <= -margin_threshold
        )
        mean_sign_pass = bool(mean_observed and trap_mean > 0 and clean_mean < 0)

        trap_direct_rows = no_thinking_by_case.get(trap_case_id, [])
        clean_direct_rows = no_thinking_by_case.get(clean_case_id, [])
        if behavior_supplied:
            trap_behavior = _label_summary(trap_direct_rows, "lure", behavior_threshold)
            clean_behavior = _label_summary(clean_direct_rows, "correct", behavior_threshold)
            behavior_observed = bool(trap_direct_rows and clean_direct_rows)
            behavior_pass = bool(
                behavior_observed and trap_behavior["pass"] and clean_behavior["pass"]
            )
        else:
            trap_behavior = None
            clean_behavior = None
            behavior_observed = False
            behavior_pass = None
        behavior = {
            "required": behavior_supplied,
            "observed": behavior_observed,
            "pass": behavior_pass,
            "trap": trap_behavior,
            "clean": clean_behavior,
        }

        token_length = _token_gate(
            trap_case_id,
            clean_case_id,
            no_thinking_by_case,
            thinking_by_case,
            max_delta=max_token_delta,
            min_ratio=min_token_ratio,
            max_ratio=max_token_ratio,
        )
        common_pass = (not behavior_supplied or behavior_pass is True) and (
            not token_length["observed"] or token_length["pass"] is True
        )
        total_gate_pass = total_pass and common_pass
        mean_gate_pass = mean_sign_pass and common_pass
        selected = total_gate_pass and mean_gate_pass

        trap_thinking_rows = thinking_by_case.get(trap_case_id, [])
        all_trap_thinking_rows.extend(trap_thinking_rows)
        thinking = _thinking_gate(trap_thinking_rows, thinking_threshold, thinking_supplied)
        reasoning_selected = selected and thinking_supplied and thinking["pass"] is True

        total_reasons: list[str] = []
        mean_reasons: list[str] = []
        if not total_observed:
            total_reasons.append("missing_total_margin")
        else:
            if trap_total < margin_threshold:
                total_reasons.append("trap_total_margin_below_threshold")
            if clean_total > -margin_threshold:
                total_reasons.append("clean_total_margin_above_negative_threshold")
        if not mean_observed:
            mean_reasons.append("missing_mean_margin")
        else:
            if trap_mean <= 0:
                mean_reasons.append("trap_mean_margin_not_positive")
            if clean_mean >= 0:
                mean_reasons.append("clean_mean_margin_not_negative")
        if behavior_supplied and behavior_pass is not True:
            total_reasons.append("direct_behavior_gate_failed")
            mean_reasons.append("direct_behavior_gate_failed")
        if token_length["observed"] and token_length["pass"] is not True:
            total_reasons.append("input_token_comparability_failed")
            mean_reasons.append("input_token_comparability_failed")

        pair_results.append(
            {
                "pair_id": pair_id,
                "semantic_id": pair["semantic_id"],
                "family": pair["family"],
                "analysis_role": pair["analysis_role"],
                "trap_case_id": trap_case_id,
                "clean_case_id": clean_case_id,
                "margins": {
                    "trap_total": trap_total,
                    "clean_total": clean_total,
                    "trap_mean": trap_mean,
                    "clean_mean": clean_mean,
                },
                "total_margin_gate": {
                    "observed": total_observed,
                    "margin_pass": total_pass,
                    "pass": total_gate_pass,
                    "reasons": total_reasons,
                },
                "mean_margin_gate": {
                    "observed": mean_observed,
                    "mean_sign_pass": mean_sign_pass,
                    "pass": mean_gate_pass,
                    "reasons": mean_reasons,
                },
                "behavior": behavior,
                "token_length": token_length,
                "selected": selected,
                "thinking": thinking,
                "reasoning_selected": reasoning_selected,
            }
        )

    total_gate_rows = [row for row in pair_results if row["total_margin_gate"]["pass"]]
    mean_gate_rows = [row for row in pair_results if row["mean_margin_gate"]["pass"]]
    selected_rows = [row for row in pair_results if row["selected"]]
    reasoning_rows = [row for row in pair_results if row["reasoning_selected"]]
    role_summary: dict[str, dict[str, int]] = {}
    for role in ("primary", "sensitivity"):
        role_rows = [row for row in pair_results if row["analysis_role"] == role]
        role_summary[role] = {
            "pairs": len(role_rows),
            "selected": sum(row["selected"] for row in role_rows),
            "thinking_evaluated": sum(row["thinking"]["observed"] for row in role_rows),
            "reasoning_selected": sum(row["reasoning_selected"] for row in role_rows),
        }

    response_case_ids = set(no_thinking_by_case) | set(thinking_by_case)
    aggregate_quality = _thinking_quality(all_trap_thinking_rows)
    return {
        "schema_version": 1,
        "dataset_id": dataset.get("dataset_id"),
        "model_id": selected_model_id,
        "rules": {
            "trap_condition": trap_condition,
            "clean_condition": clean_condition,
            "total_margin": {
                "measure": "baseline_margin",
                "trap_minimum": margin_threshold,
                "clean_maximum": -margin_threshold,
            },
            "mean_margin": {
                "measure": "baseline_mean_margin",
                "trap_sign": "positive",
                "clean_sign": "negative",
            },
            "direct_behavior": {
                "required_when_input_supplied": True,
                "trap_target": "lure",
                "clean_target": "correct",
                "minimum_fraction": behavior_threshold,
            },
            "input_tokens": {
                "maximum_absolute_delta": max_token_delta,
                "minimum_ratio": min_token_ratio,
                "maximum_ratio": max_token_ratio,
                "applied_when_available": True,
            },
            "thinking_validation": {
                "trap_target": "correct",
                "minimum_fraction": thinking_threshold,
                "affects_screening_selection": False,
                "cap_and_completion_quality_reported_separately": True,
            },
            "analysis_roles": {
                "primary": "main analysis",
                "sensitivity": "assumption-sensitive seed; report separately",
            },
            "selection": "intersection of total-margin and mean-margin gates",
        },
        "summary": {
            "pairs": len(pair_results),
            "total_margin_pass": len(total_gate_rows),
            "mean_margin_pass": len(mean_gate_rows),
            "selected": len(selected_rows),
            "thinking_evaluated": sum(row["thinking"]["observed"] for row in pair_results),
            "reasoning_selected": len(reasoning_rows),
            "by_analysis_role": role_summary,
            "thinking_trap_quality": aggregate_quality,
        },
        "selected_pair_ids": [row["pair_id"] for row in selected_rows],
        "selected_trap_case_ids": [row["trap_case_id"] for row in selected_rows],
        "selected_primary_pair_ids": [
            row["pair_id"] for row in selected_rows if row["analysis_role"] == "primary"
        ],
        "selected_primary_trap_case_ids": [
            row["trap_case_id"] for row in selected_rows if row["analysis_role"] == "primary"
        ],
        "selected_sensitivity_pair_ids": [
            row["pair_id"] for row in selected_rows if row["analysis_role"] == "sensitivity"
        ],
        "selected_sensitivity_trap_case_ids": [
            row["trap_case_id"] for row in selected_rows if row["analysis_role"] == "sensitivity"
        ],
        "reasoning_selected_pair_ids": [row["pair_id"] for row in reasoning_rows],
        "reasoning_selected_trap_case_ids": [row["trap_case_id"] for row in reasoning_rows],
        "pairs": pair_results,
        "diagnostics": {
            "unknown_margin_case_ids": sorted(margin_case_ids - dataset_case_ids),
            "unknown_response_case_ids": sorted(response_case_ids - dataset_case_ids),
            "dataset_case_ids_without_margins": sorted(dataset_case_ids - margin_case_ids),
        },
    }


def _format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def _format_gate(value: Any) -> str:
    if value is None:
        return "—"
    return "PASS" if value else "FAIL"


def _escape_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render a concise, human-readable screening report."""

    summary = result["summary"]
    rules = result["rules"]
    lines = [
        "# Clean-twin screening report",
        "",
        f"- Dataset: `{result.get('dataset_id') or 'unknown'}`",
        f"- Model: `{result.get('model_id') or 'not supplied'}`",
        (
            f"- Total margin: trap ≥ {rules['total_margin']['trap_minimum']}, "
            f"clean ≤ {rules['total_margin']['clean_maximum']}"
        ),
        "- Mean margin check: trap > 0 and clean < 0",
        (
            f"- Result: {summary['selected']}/{summary['pairs']} robust pairs "
            f"(total-margin {summary['total_margin_pass']}, "
            f"mean-margin {summary['mean_margin_pass']})"
        ),
        (
            f"- By role: primary {summary['by_analysis_role']['primary']['selected']}/"
            f"{summary['by_analysis_role']['primary']['pairs']}, sensitivity "
            f"{summary['by_analysis_role']['sensitivity']['selected']}/"
            f"{summary['by_analysis_role']['sensitivity']['pairs']}"
        ),
        "",
        (
            "| Pair | Role | Trap/clean total | Trap/clean mean | Direct behavior | "
            "Tokens | Total gate | Mean gate | Selected | Thinking | Cap |"
        ),
        "|---|---|---:|---:|---|---|---|---|---|---|---|",
    ]
    for row in result["pairs"]:
        margins = row["margins"]
        behavior = row["behavior"]
        if behavior["required"] and not behavior["observed"]:
            direct = "NOT RUN"
        elif behavior["required"]:
            direct = _format_gate(behavior["pass"])
        else:
            direct = "—"
        tokens = row["token_length"]
        if tokens["observed"]:
            token_text = (
                f"Δ{_format_number(tokens['absolute_delta'])}, r={_format_number(tokens['ratio'])}"
            )
            token_text += f" ({_format_gate(tokens['pass'])})"
        else:
            token_text = "—"
        thinking = row["thinking"]
        thinking_text = _format_gate(thinking["pass"]) if thinking["observed"] else "—"
        cap_quality = thinking["quality"]
        cap_text = (
            f"{cap_quality['hit_max_tokens']}/{cap_quality['cap_observed']}"
            if cap_quality["cap_observed"]
            else "—"
        )
        cells = [
            row["pair_id"],
            row["analysis_role"],
            f"{_format_number(margins['trap_total'])} / {_format_number(margins['clean_total'])}",
            f"{_format_number(margins['trap_mean'])} / {_format_number(margins['clean_mean'])}",
            direct,
            token_text,
            _format_gate(row["total_margin_gate"]["pass"]),
            _format_gate(row["mean_margin_gate"]["pass"]),
            _format_gate(row["selected"]),
            thinking_text,
            cap_text,
        ]
        lines.append("| " + " | ".join(_escape_cell(cell) for cell in cells) + " |")

    selected_pairs = result.get("selected_pair_ids", [])
    selected_traps = result.get("selected_trap_case_ids", [])
    quality = summary["thinking_trap_quality"]
    lines.extend(
        [
            "",
            "## Selected IDs",
            "",
            "- Pair IDs: " + (", ".join(f"`{item}`" for item in selected_pairs) or "none"),
            "- Trap case IDs: " + (", ".join(f"`{item}`" for item in selected_traps) or "none"),
            "",
            "## Thinking-run quality (trap surfaces only)",
            "",
            (
                f"- Correctness is a separate validation gate. Token-cap hits: "
                f"{quality['hit_max_tokens']}/{quality['cap_observed']}; incomplete thinking: "
                f"{quality['incomplete']}/{quality['completion_observed']}."
            ),
            "- Cap/completion quality does not change margin/behavior selection.",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = ["render_markdown", "screen_clean_twin_candidates"]

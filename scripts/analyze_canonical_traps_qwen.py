"""Canonical traps on Qwen: scale curve, surface contrast, and sign agreement.

Joins the phenomenon margins (and, when present, the constrained binary-choice
responses) against the committed dataset. The quantities that matter:

    famous preference   margin > 0 on modified surfaces means the model prefers
                        the memorized canonical answer over the correct one
    retrieval control   on original surfaces the canonical answer IS correct, so
                        margin < 0 there means the key is retrieved
    surface contrast    backgrounded minus focused, per seed: the focus effect
                        measured continuously rather than by firing counts
    sign agreement      the session rule: a margin claim counts only when the
                        behavioral readout points the same way

Usage:
    uv run python scripts/analyze_canonical_traps_qwen.py \
        --margins results/runs/*_canon_margin_*/artifacts/phenomenon.csv \
        --responses results/runs/*_00_canon_*/artifacts/responses.json

The historical ``qwen_report.json`` schema is kept unchanged.  When response
files are supplied, a second ``*_reasoning_gap.json`` report adds thinking-on /
thinking-off cells, paired transitions, and generation-quality diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"
DEFAULT_OUTPUT = ROOT / "results" / "canonical_traps_final" / "qwen_report.json"


def scale_of(name: str) -> str:
    match = re.findall(r"\d+b(?:[-_]?a\d+b)?", name.lower())
    return re.sub(r"[^a-z0-9]", "", match[-1]) if match else name


def status_of(note: str) -> str:
    match = re.search(r"status=([a-z_]+)", note)
    return match.group(1) if match else "unknown"


def status_group(status: str) -> str:
    """Match the status grouping used by the historical behavioral report."""

    if status in ("validated_firing", "subthreshold", "oracle_excluded"):
        return "firing_pool"
    return status


def mode_of(row: dict[str, Any]) -> str:
    """Normalize old and current response rows to the three generation modes."""

    enabled = row.get("enable_thinking")
    if enabled is True:
        return "thinking"
    if enabled is False:
        return "non_thinking"
    return str(row.get("mode") or "base_completion")


def answer_bucket(row: dict[str, Any]) -> str:
    """Keep the two constrained labels and pool every protocol failure as other."""

    label = row.get("answer_label")
    return str(label) if label in ("correct", "lure") else "other"


def _dimensions(info: dict[str, str]) -> tuple[tuple[str, str], ...]:
    """Actual and pooled status/condition cells for one canonical item."""

    status = status_group(info["status"])
    condition = info["condition"]
    dimensions = [
        (status, condition),
        (status, "all"),
        ("all", condition),
        ("all", "all"),
    ]
    if condition in ("backgrounded", "focused"):
        # Original items are retrieval controls: their canonical answer is correct.
        # Pool the two genuinely modified surfaces separately so the reasoning-gap
        # gate is not diluted by controls that are expected to remain correct.
        dimensions.extend(((status, "modified"), ("all", "modified")))
    return tuple(dimensions)


def load_meta() -> dict[str, dict[str, str]]:
    payload = read_json(DATASET)
    return {
        row["case_id"]: {
            "seed": row["pair_id"],
            "condition": row["condition"],
            "family": row["family"],
            "status": status_of(row.get("note", "")),
        }
        for row in payload["cases"]
    }


def margin_summary(
    paths: list[Path], meta: dict[str, dict[str, str]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in paths:
        scale = scale_of(path.parent.parent.name)
        margins: dict[str, float] = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                margins[row["case_id"]] = float(row["baseline_margin"])
        by_group: dict[tuple[str, str], list[float]] = defaultdict(list)
        per_seed: dict[str, dict[str, float]] = defaultdict(dict)
        for case_id, value in margins.items():
            info = meta.get(case_id)
            if info is None:
                continue
            group_status = (
                "firing_pool"
                if info["status"] in ("validated_firing", "subthreshold", "oracle_excluded")
                else info["status"]
            )
            by_group[(group_status, info["condition"])].append(value)
            by_group[("all", info["condition"])].append(value)
            per_seed[info["seed"]][info["condition"]] = value
        contrasts = [
            surfaces["backgrounded"] - surfaces["focused"]
            for surfaces in per_seed.values()
            if "backgrounded" in surfaces and "focused" in surfaces
        ]
        out[scale] = {
            "cells": {
                f"{status}/{condition}": {
                    "n": len(values),
                    "mean_margin": mean(values),
                    "famous_preferred": sum(1 for v in values if v > 0) / len(values),
                }
                for (status, condition), values in sorted(by_group.items())
            },
            "bg_minus_focused": {
                "n": len(contrasts),
                "mean": mean(contrasts) if contrasts else 0.0,
                "frac_positive": (
                    sum(1 for v in contrasts if v > 0) / len(contrasts) if contrasts else 0.0
                ),
            },
            "per_seed": {
                seed: {k: round(v, 3) for k, v in surfaces.items()}
                for seed, surfaces in sorted(per_seed.items())
            },
        }
    return out


def behavioral_summary(
    paths: list[Path], meta: dict[str, dict[str, str]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in paths:
        rows = read_json(path)
        by_scale: dict[str, dict[tuple[str, str], list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in rows:
            info = meta.get(row["case_id"])
            if info is None or row.get("enable_thinking"):
                continue
            scale = scale_of(row["model_id"])
            lure = 1 if row["answer_label"] == "lure" else 0
            group_status = (
                "firing_pool"
                if info["status"] in ("validated_firing", "subthreshold", "oracle_excluded")
                else info["status"]
            )
            by_scale[scale][(group_status, info["condition"])].append(lure)
            by_scale[scale][("all", info["condition"])].append(lure)
        for scale, groups in by_scale.items():
            out[scale] = {
                f"{status}/{condition}": {
                    "n": len(values),
                    "lure_rate": sum(values) / len(values),
                }
                for (status, condition), values in sorted(groups.items())
            }
    return out


def load_response_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """Load responses and retain their file identity for safe off/on pairing.

    A model, seed, and case can legitimately recur in separate runs.  Pairing
    across files would silently join independent samples, so the source file is
    part of the pair key in the detailed report.
    """

    output: list[dict[str, Any]] = []
    for source_index, path in enumerate(paths):
        payload = read_json(path)
        if not isinstance(payload, list):
            raise TypeError(f"response file must contain a JSON list: {path}")
        for row_index, row in enumerate(payload):
            if not isinstance(row, dict):
                raise TypeError(f"response row {row_index} is not an object: {path}")
            output.append(
                {
                    **row,
                    "_response_file": str(path),
                    "_response_file_index": source_index,
                    "_response_row_index": row_index,
                }
            )
    return output


def mode_status_condition_cells(
    rows: list[dict[str, Any]], meta: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """Accuracy and lure rate for each model/mode/status/condition cell."""

    groups: dict[tuple[str, str, str, str], dict[str, int]] = defaultdict(
        lambda: {"n": 0, "correct": 0, "lure": 0, "other": 0}
    )
    for row in rows:
        info = meta.get(str(row.get("case_id")))
        if info is None:
            continue
        model = str(row.get("model_id") or "unknown")
        mode = mode_of(row)
        label = answer_bucket(row)
        for status, condition in _dimensions(info):
            bucket = groups[(model, mode, status, condition)]
            bucket["n"] += 1
            bucket[label] += 1

    output = []
    for (model, mode, status, condition), counts in sorted(groups.items()):
        total = counts["n"]
        output.append(
            {
                "model": model,
                "mode": mode,
                "status": status,
                "condition": condition,
                **counts,
                "accuracy": counts["correct"] / total if total else 0.0,
                "lure_rate": counts["lure"] / total if total else 0.0,
            }
        )
    return output


def _transition_cell(
    model: str,
    status: str,
    condition: str,
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    transition_counts: dict[str, int] = defaultdict(int)
    for off_label, on_label in pairs:
        transition_counts[f"{off_label}_to_{on_label}"] += 1

    total = len(pairs)
    off_correct = sum(off == "correct" for off, _ in pairs)
    on_correct = sum(on == "correct" for _, on in pairs)
    off_lure = sum(off == "lure" for off, _ in pairs)
    on_lure = sum(on == "lure" for _, on in pairs)
    lure_recovered = transition_counts["lure_to_correct"]
    correct_regressed = sum(
        count
        for transition, count in transition_counts.items()
        if transition.startswith("correct_to_") and transition != "correct_to_correct"
    )
    discordant = lure_recovered + correct_regressed
    smaller = min(lure_recovered, correct_regressed)
    mcnemar_exact_p = (
        min(
            1.0,
            2.0
            * sum(math.comb(discordant, k) for k in range(smaller + 1))
            / (2**discordant),
        )
        if discordant
        else 1.0
    )
    return {
        "model": model,
        "status": status,
        "condition": condition,
        "n_pairs": total,
        "off_accuracy": off_correct / total if total else 0.0,
        "on_accuracy": on_correct / total if total else 0.0,
        "accuracy_delta_on_minus_off": (on_correct - off_correct) / total if total else 0.0,
        "off_lure_rate": off_lure / total if total else 0.0,
        "on_lure_rate": on_lure / total if total else 0.0,
        "lure_rate_delta_on_minus_off": (on_lure - off_lure) / total if total else 0.0,
        "lure_recovery_rate": lure_recovered / off_lure if off_lure else None,
        "correct_regression_rate": correct_regressed / off_correct if off_correct else None,
        "n_improved": lure_recovered,
        "n_regressed": correct_regressed,
        "n_discordant": discordant,
        "mcnemar_exact_p": mcnemar_exact_p,
        "transitions": dict(sorted(transition_counts.items())),
    }


def paired_off_to_on(
    rows: list[dict[str, Any]], meta: dict[str, dict[str, str]]
) -> dict[str, Any]:
    """Pair answer-only and thinking responses within the same response file."""

    keyed: dict[tuple[int, str, Any, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    ignored_modes = 0
    for row in rows:
        mode = mode_of(row)
        if mode not in ("non_thinking", "thinking"):
            ignored_modes += 1
            continue
        case_id = str(row.get("case_id") or "")
        if case_id not in meta:
            continue
        key = (
            int(row.get("_response_file_index", 0)),
            str(row.get("model_id") or "unknown"),
            row.get("seed"),
            case_id,
        )
        keyed[key][mode].append(row)

    groups: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    off_only = 0
    on_only = 0
    duplicate_key_mode_rows = 0
    total_pairs = 0
    pair_records = []
    for (_, model, seed, case_id), modes in keyed.items():
        off_rows = modes.get("non_thinking", [])
        on_rows = modes.get("thinking", [])
        duplicate_key_mode_rows += max(0, len(off_rows) - 1) + max(0, len(on_rows) - 1)
        paired_n = min(len(off_rows), len(on_rows))
        total_pairs += paired_n
        off_only += len(off_rows) - paired_n
        on_only += len(on_rows) - paired_n
        info = meta[case_id]
        for off_row, on_row in zip(off_rows[:paired_n], on_rows[:paired_n], strict=True):
            labels = (answer_bucket(off_row), answer_bucket(on_row))
            pair_records.append(
                {
                    "response_file": off_row.get("_response_file", ""),
                    "model": model,
                    "seed": seed,
                    "case_id": case_id,
                    "pair_id": info["seed"],
                    "family": info["family"],
                    "status": status_group(info["status"]),
                    "raw_status": info["status"],
                    "condition": info["condition"],
                    "off_label": labels[0],
                    "on_label": labels[1],
                    "transition": f"{labels[0]}_to_{labels[1]}",
                    "on_thinking_completed": on_row.get("thinking_completed"),
                    "on_hit_max_tokens": on_row.get("hit_max_tokens"),
                    "on_reasoning_tokens": _reasoning_tokens(on_row),
                    "on_reasoning_chars": _reasoning_chars(on_row),
                }
            )
            for status, condition in _dimensions(info):
                groups[(model, status, condition)].append(labels)

    return {
        "pair_key": ["response_file", "model", "seed", "case_id"],
        "n_pairs": total_pairs,
        "unpaired_non_thinking": off_only,
        "unpaired_thinking": on_only,
        "duplicate_key_mode_rows": duplicate_key_mode_rows,
        "ignored_non_binary_modes": ignored_modes,
        "pairs": pair_records,
        "cells": [
            _transition_cell(model, status, condition, pairs)
            for (model, status, condition), pairs in sorted(groups.items())
        ],
    }


def _reasoning_chars(row: dict[str, Any]) -> int | None:
    thinking = row.get("thinking")
    if isinstance(thinking, str):
        return len(thinking)
    value = row.get("reasoning_chars")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _reasoning_tokens(row: dict[str, Any]) -> int | None:
    value = row.get("reasoning_tokens")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _quality_cell(
    model: str,
    mode: str,
    status: str,
    condition: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    completion = [
        row["thinking_completed"]
        for row in rows
        if isinstance(row.get("thinking_completed"), bool)
    ]
    hit_max = [row["hit_max_tokens"] for row in rows if isinstance(row.get("hit_max_tokens"), bool)]
    token_lengths = [
        length for row in rows if (length := _reasoning_tokens(row)) is not None
    ]
    lengths = [length for row in rows if (length := _reasoning_chars(row)) is not None]
    reasoning_present = sum(length > 0 for length in lengths)
    return {
        "model": model,
        "mode": mode,
        "status": status,
        "condition": condition,
        "n": len(rows),
        "thinking_completed_observed_n": len(completion),
        "thinking_completed": sum(completion),
        "thinking_completion_rate": sum(completion) / len(completion) if completion else None,
        "hit_max_tokens_observed_n": len(hit_max),
        "hit_max_tokens": sum(hit_max),
        "hit_max_tokens_rate": sum(hit_max) / len(hit_max) if hit_max else None,
        "reasoning_tokens_observed_n": len(token_lengths),
        "reasoning_tokens_mean": mean(token_lengths) if token_lengths else None,
        "reasoning_tokens_median": median(token_lengths) if token_lengths else None,
        "reasoning_tokens_max": max(token_lengths) if token_lengths else None,
        "reasoning_chars_observed_n": len(lengths),
        "reasoning_present": reasoning_present,
        "reasoning_present_rate": reasoning_present / len(lengths) if lengths else None,
        "reasoning_chars_mean": mean(lengths) if lengths else None,
        "reasoning_chars_median": median(lengths) if lengths else None,
        "reasoning_chars_max": max(lengths) if lengths else None,
    }


def thinking_quality_cells(
    rows: list[dict[str, Any]], meta: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """Tokenizer-free reasoning length and completion/truncation diagnostics."""

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        info = meta.get(str(row.get("case_id")))
        if info is None:
            continue
        model = str(row.get("model_id") or "unknown")
        mode = mode_of(row)
        for status, condition in _dimensions(info):
            groups[(model, mode, status, condition)].append(row)
    return [
        _quality_cell(model, mode, status, condition, grouped_rows)
        for (model, mode, status, condition), grouped_rows in sorted(groups.items())
    ]


def reasoning_gap_summary(
    rows: list[dict[str, Any]],
    meta: dict[str, dict[str, str]],
    *,
    response_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Build the additive report for the canonical off/on decision gate."""

    models = sorted({str(row.get("model_id") or "unknown") for row in rows})
    return {
        "dataset": str(DATASET),
        "response_files": [str(path) for path in (response_files or [])],
        "n_responses": len(rows),
        "models": models,
        "mode_status_condition": mode_status_condition_cells(rows, meta),
        "paired_off_to_on": paired_off_to_on(rows, meta),
        "thinking_quality": {
            "reasoning_length_unit": "characters",
            "exact_reasoning_tokens_when_available": True,
            "tokenizer_used": False,
            "cells": thinking_quality_cells(rows, meta),
        },
        "reading": (
            "accuracy_delta_on_minus_off > 0 and lure_rate_delta_on_minus_off < 0 "
            "indicate reflective recovery. Completion and hit-max rates must be read "
            "before interpreting the paired effect; reasoning length is measured as "
            "characters in the saved thinking field, without loading a tokenizer."
        ),
    }


def default_reasoning_output(output: Path) -> Path:
    if output.name == "qwen_report.json":
        return output.with_name("qwen_reasoning_gap_report.json")
    suffix = output.suffix or ".json"
    return output.with_name(f"{output.stem}_reasoning_gap{suffix}")


def run(args: argparse.Namespace) -> Path:
    meta = load_meta()
    response_paths = list(args.responses or [])
    report = {
        "dataset": str(DATASET),
        "margins": margin_summary(args.margins, meta),
        "behavioral_thinking_off": behavioral_summary(response_paths, meta),
        "reading": (
            "Modified surfaces: margin > 0 / lure choice = trapped by the memorized "
            "answer. Original surfaces: margin < 0 / correct choice = the key is "
            "retrieved. bg_minus_focused > 0 = the focus effect exists on this model."
        ),
    }
    write_json(args.output, report)
    if response_paths:
        reasoning_output = getattr(args, "reasoning_output", None)
        reasoning_output = reasoning_output or default_reasoning_output(args.output)
        response_rows = load_response_rows(response_paths)
        write_json(
            reasoning_output,
            reasoning_gap_summary(response_rows, meta, response_files=response_paths),
        )
        print(f"REASONING_GAP_REPORT={reasoning_output}", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:60])
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margins", type=Path, nargs="*", default=[])
    parser.add_argument("--responses", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reasoning-output",
        type=Path,
        help="Separate off/on transition and thinking-quality JSON report",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

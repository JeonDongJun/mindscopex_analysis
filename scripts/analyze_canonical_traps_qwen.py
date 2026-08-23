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
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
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


def run(args: argparse.Namespace) -> Path:
    meta = load_meta()
    report = {
        "dataset": str(DATASET),
        "margins": margin_summary(args.margins, meta),
        "behavioral_thinking_off": behavioral_summary(args.responses or [], meta),
        "reading": (
            "Modified surfaces: margin > 0 / lure choice = trapped by the memorized "
            "answer. Original surfaces: margin < 0 / correct choice = the key is "
            "retrieved. bg_minus_focused > 0 = the focus effect exists on this model."
        ),
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:60])
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margins", type=Path, nargs="+", required=True)
    parser.add_argument("--responses", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

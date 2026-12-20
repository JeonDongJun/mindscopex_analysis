"""Turn frontier reasoning-off answers into per-case firing labels.

The frontier arm answers a canonical trap directly -- no reasoning, one number --
so its readout is *behavioural*, not a log-probability margin. That matters
downstream: :mod:`mindscopex_analysis.trap_structure` refuses to pool scores from
different protocols, and these rows carry ``protocol="behavior"`` so they can
never be silently compared against a Qwen choice margin.

One sample per case is not enough. The design history records a seed that looked
like 50% firing at n=2 and measured 0% at n=8, so a case is labelled only when it
has at least ``min_samples`` answers, and the per-case rate is reported alongside
the label rather than replaced by it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Row = Mapping[str, Any]

#: A case fires when it produces the memorised answer on at least this share of
#: samples. 0.25 is the gate the frontier pilots used (design doc section 5).
DEFAULT_FIRE_RATE = 0.25

#: Below this many answers a rate is not read as evidence either way.
DEFAULT_MIN_SAMPLES = 4


def _label_of(row: Row) -> str:
    label = row.get("label") or row.get("answer_label")
    return str(label) if label in ("correct", "lure", "both") else "other"


def summarize_cases(
    rows: Iterable[Row],
    *,
    fire_rate: float = DEFAULT_FIRE_RATE,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> list[dict[str, Any]]:
    """Per (model, case) firing rates and labels from raw frontier answers.

    ``both`` answers -- text containing the correct value and the famous one --
    count towards neither rate. They are reported so a case that mostly produces
    them is visible as a prompt problem rather than a firing trap.
    """

    if not 0.0 < fire_rate <= 1.0:
        raise ValueError("fire_rate must be in (0, 1]")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")

    grouped: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"response row {index}: expected an object")
        case_id = str(row.get("case_id") or "").strip()
        if not case_id:
            raise ValueError(f"response row {index}: missing case_id")
        grouped[(str(row.get("model") or "unknown"), case_id)].append(row)

    out: list[dict[str, Any]] = []
    for (model, case_id), group in sorted(grouped.items()):
        labels = [_label_of(row) for row in group]
        n = len(labels)
        lure = labels.count("lure")
        correct = labels.count("correct")
        both = labels.count("both")
        other = labels.count("other")
        rate = lure / n
        enough = n >= min_samples
        first = group[0]
        out.append(
            {
                "model": model,
                "case_id": case_id,
                "family": first.get("family"),
                "condition": first.get("condition"),
                "semantic_id": first.get("semantic_id") or first.get("pair_id"),
                "n_samples": n,
                "lure": lure,
                "correct": correct,
                "both": both,
                "other": other,
                "famous_rate": rate,
                "accuracy": correct / n,
                "enough_samples": enough,
                "fired": (rate >= fire_rate) if enough else None,
                "protocol": "behavior",
            }
        )
    return out


def condition_summary(cases: Sequence[Row]) -> list[dict[str, Any]]:
    """Firing rates per (model, condition), the headline frontier comparison."""

    grouped: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for case in cases:
        grouped[(str(case.get("model")), str(case.get("condition")))].append(case)

    out: list[dict[str, Any]] = []
    for (model, condition), group in sorted(grouped.items()):
        rates = [float(c["famous_rate"]) for c in group]
        labelled = [c for c in group if c.get("fired") is not None]
        out.append(
            {
                "model": model,
                "condition": condition,
                "n_cases": len(group),
                "mean_famous_rate": sum(rates) / len(rates) if rates else 0.0,
                "mean_accuracy": (
                    sum(float(c["accuracy"]) for c in group) / len(group) if group else 0.0
                ),
                "n_fired": sum(1 for c in labelled if c["fired"]),
                "n_labelled": len(labelled),
            }
        )
    return out


def render_markdown(
    cases: Sequence[Row],
    conditions: Sequence[Row],
    *,
    fire_rate: float = DEFAULT_FIRE_RATE,
) -> str:
    """Render the frontier screen as a short review table."""

    lines = [
        "# Frontier reasoning-off screen",
        "",
        f"- a case fires when the memorised answer appears on >= {fire_rate:.0%} of samples",
        f"- cases: {len(cases)}",
        "",
        "## By condition",
        "",
        "| model | condition | cases | mean famous rate | mean accuracy | fired |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in conditions:
        lines.append(
            f"| {row['model']} | {row['condition']} | {row['n_cases']} "
            f"| {row['mean_famous_rate']:.2f} | {row['mean_accuracy']:.2f} "
            f"| {row['n_fired']}/{row['n_labelled']} |"
        )
    firing = [c for c in cases if c.get("fired")]
    lines += ["", f"## Firing cases ({len(firing)})", ""]
    if firing:
        lines += ["| model | case | famous rate | n |", "|---|---|---:|---:|"]
        for row in sorted(firing, key=lambda r: -float(r["famous_rate"])):
            lines.append(
                f"| {row['model']} | {row['case_id']} | {row['famous_rate']:.2f} "
                f"| {row['n_samples']} |"
            )
    else:
        lines.append("None. On this set the frontier arm does not fall for the trap.")
    return "\n".join(lines) + "\n"

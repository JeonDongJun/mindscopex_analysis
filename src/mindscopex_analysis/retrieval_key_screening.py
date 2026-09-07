"""Screen candidate memes for a live retrieval key before any trap is authored.

The canonical-trap firing law needs the meme's original answer to be *retrieved*
rather than computed (condition R, ``docs/canonical_traps_v1_design.md`` section
11). That is a property of the unmodified problem, so it can be measured with one
prompt per meme -- before the expensive part, which is authoring three surfaces
and preregistering a prediction for each.

The probe inverts the usual sign convention on purpose. ``correct_answer`` is the
meme's famous answer, so ``margin = logprob(lure) - logprob(correct)`` is
**negative** when the key is alive. A meme whose margin sits at or above zero has
no cached answer to trap, and no edit will make one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from typing import Any

Row = Mapping[str, Any]

#: A margin of -1 nat is an e-fold preference for the famous answer. Below that
#: the key exists but is not dominant, which is where condition R starts to fail.
DEFAULT_MARGIN_THRESHOLD = 1.0

VERDICTS = (
    "key_alive",
    "key_weak",
    "key_dead",
    "protocol_discordant",
    "length_discordant",
    "unmeasured",
)


def _text(value: Any, *, field: str, context: str) -> str:
    result = "" if value is None else str(value).strip()
    if not result:
        raise ValueError(f"{context}: missing {field}")
    return result


def _optional_float(value: Any, *, field: str, context: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: {field}={value!r} is not a number") from exc
    if not isfinite(number):
        raise ValueError(f"{context}: {field}={value!r} is not finite")
    return number


def _index_phenomenon(rows: Iterable[Row]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"phenomenon row {index}: expected an object")
        context = f"phenomenon row {index}"
        case_id = _text(row.get("case_id"), field="case_id", context=context)
        if case_id in indexed:
            raise ValueError(f"phenomenon: duplicate case_id {case_id!r}")
        # The current protocol-aligned scorer writes ``choice_margin`` for the
        # single token where the two answer branches first differ. Older
        # phenomenon runs wrote total/mean full-string margins. Accept both so
        # archived screens remain reproducible while new runs avoid the length
        # and prompt mismatch of the old metric.
        choice_margin = _optional_float(
            row.get("choice_margin"), field="choice_margin", context=context
        )
        total_value = row.get("baseline_margin")
        if total_value is None or (isinstance(total_value, str) and not total_value.strip()):
            total_value = choice_margin
        mean_value = row.get("baseline_mean_margin")
        if mean_value is None or (isinstance(mean_value, str) and not mean_value.strip()):
            mean_value = choice_margin
        indexed[case_id] = {
            "baseline_margin": _optional_float(
                total_value, field="baseline_margin", context=context
            ),
            "baseline_mean_margin": _optional_float(
                mean_value,
                field="baseline_mean_margin",
                context=context,
            ),
        }
    return indexed


def _index_responses(rows: Sequence[Row] | None) -> dict[str, list[str]]:
    """Collect answer labels per case from reasoning-off constrained generation."""

    if rows is None:
        return {}
    labels: dict[str, list[str]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"response row {index}: expected an object")
        context = f"response row {index}"
        case_id = _text(row.get("case_id"), field="case_id", context=context)
        label = row.get("answer_label")
        labels.setdefault(case_id, []).append(
            str(label) if label in ("correct", "lure") else "other"
        )
    return labels


def _signs_agree(total: float | None, mean: float | None) -> bool:
    """Whether the total and per-token margins point the same way.

    A long famous answer can carry the total margin on length alone, so the
    per-token mean has to agree before the total is read as a preference.
    """

    if total is None or mean is None:
        return True
    if total == 0.0 or mean == 0.0:
        return total == mean
    return (total > 0) == (mean > 0)


def _margin_verdict(margin: float, threshold: float) -> str:
    if margin <= -threshold:
        return "key_alive"
    return "key_weak" if margin < 0.0 else "key_dead"


def screen_retrieval_key_candidates(
    dataset: Mapping[str, Any],
    phenomenon_rows: Iterable[Row],
    no_thinking_rows: Sequence[Row] | None = None,
    *,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    behavior_threshold: float = 2 / 3,
) -> dict[str, Any]:
    """Decide which candidate memes are worth authoring traps for.

    ``no_thinking_rows`` is optional: with no behavioural input a meme is judged
    on margin alone and never marked discordant. Once responses are supplied, a
    meme whose margin and behaviour disagree is held back as
    ``protocol_discordant`` rather than counted either way -- the same rule the
    clean-twin screen uses, for the same reason (the two readouts do not share a
    prompt format).
    """

    if not isinstance(dataset, Mapping):
        raise ValueError("dataset must be an object")
    if margin_threshold < 0.0:
        raise ValueError("margin_threshold must be non-negative")
    if not 0.0 < behavior_threshold <= 1.0:
        raise ValueError("behavior_threshold must be in (0, 1]")

    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset must carry a non-empty 'cases' list")

    margins = _index_phenomenon(phenomenon_rows)
    behavior_supplied = no_thinking_rows is not None
    labels = _index_responses(no_thinking_rows)

    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        context = f"case {index}"
        case_id = _text(case.get("case_id"), field="case_id", context=context)
        meme = _text(case.get("pair_id"), field="pair_id", context=context)
        measured = margins.get(case_id)
        total = None if measured is None else measured["baseline_margin"]
        mean = None if measured is None else measured["baseline_mean_margin"]

        observed = labels.get(case_id, [])
        famous_rate: float | None = None
        if observed:
            famous_rate = sum(1 for label in observed if label == "correct") / len(observed)
        behavior_pass: bool | None = None
        if behavior_supplied:
            behavior_pass = famous_rate is not None and famous_rate >= behavior_threshold

        if total is None:
            verdict = "unmeasured"
        elif not _signs_agree(total, mean):
            verdict = "length_discordant"
        else:
            verdict = _margin_verdict(total, margin_threshold)
            if behavior_pass is not None:
                margin_says_alive = verdict == "key_alive"
                if margin_says_alive != behavior_pass:
                    verdict = "protocol_discordant"

        results.append(
            {
                "meme": meme,
                "case_id": case_id,
                "family": str(case.get("family") or ""),
                "margin": total,
                "mean_margin": mean,
                "famous_rate": famous_rate,
                "n_responses": len(observed),
                "behavior_pass": behavior_pass,
                "verdict": verdict,
                "planned_edit_classes": list(case.get("planned_edit_classes") or []),
            }
        )

    results.sort(key=lambda row: (row["margin"] is None, row["margin"] or 0.0))
    counts = {verdict: 0 for verdict in VERDICTS}
    for row in results:
        counts[row["verdict"]] += 1

    promoted = [row for row in results if row["verdict"] == "key_alive"]
    return {
        "dataset_id": str(dataset.get("dataset_id") or ""),
        "margin_threshold": margin_threshold,
        "behavior_threshold": behavior_threshold,
        "behavior_supplied": behavior_supplied,
        "n_memes": len(results),
        "verdict_counts": counts,
        "n_promoted": len(promoted),
        "promoted": [
            {"meme": row["meme"], "planned_edit_classes": row["planned_edit_classes"]}
            for row in promoted
        ],
        "reading": (
            "correct_answer is the famous answer, so margin <= -threshold means the "
            "retrieval key is alive. Only key_alive memes are worth authoring trap "
            "surfaces for; key_dead memes cannot be rescued by any edit class."
        ),
        "memes": results,
    }


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render one screening result as a short review table."""

    lines = [
        f"# Retrieval-key screen — {result.get('dataset_id', '')}",
        "",
        f"- margin threshold: {result['margin_threshold']:+.2f} nat (alive when margin is below)",
        f"- behaviour supplied: {'yes' if result['behavior_supplied'] else 'no'}",
        f"- promoted to trap authoring: **{result['n_promoted']}** of {result['n_memes']}",
        "",
        "| meme | family | margin | mean | famous rate | verdict | planned edits |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in result["memes"]:
        margin = "—" if row["margin"] is None else f"{row['margin']:+.2f}"
        mean = "—" if row["mean_margin"] is None else f"{row['mean_margin']:+.3f}"
        rate = "—" if row["famous_rate"] is None else f"{row['famous_rate']:.2f}"
        edits = ", ".join(row["planned_edit_classes"])
        lines.append(
            f"| {row['meme']} | {row['family']} | {margin} | {mean} | {rate} "
            f"| {row['verdict']} | {edits} |"
        )
    lines += ["", "## Verdict counts", ""]
    for verdict, count in result["verdict_counts"].items():
        lines.append(f"- {verdict}: {count}")
    return "\n".join(lines) + "\n"

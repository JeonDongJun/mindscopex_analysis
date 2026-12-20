"""Measure the structure of a canonical trap, so the firing law can be tested.

The firing law (``docs/canonical_traps_v1_design.md`` sections 10-12) is stated
in prose: keep the meme's *retrieval key* intact, put the decisive edit in a
*backgrounded* position, keep the answer one or two steps away. Those three
phrases have never been numbers, so the law could be quoted but not checked --
and two authoring rounds then produced 0 of 23 firing traps while apparently
obeying it.

This module turns each phrase into a measurable feature of the surface pair
(original, edited), computed from text alone with no model:

``similarity_to_original``  how much of the meme wording survives (retrieval key)
``first_edit_position``     where the decisive edit starts, as a fraction
``n_edit_spans``            how scattered the edit is
``edit_word_count``         how much text the edit adds or replaces

With those, "backgrounded" stops being a judgement call: a backgrounded edit is
one short span late in the prompt, a foregrounded one restates the constraint in
its own clause and shows up as several spans starting earlier.

Nothing here decides whether a trap fires -- that is measured. The point is to
be able to ask *which* structural features separate the traps that fire from the
ones that do not, using the negatives that the failed authoring rounds produced.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean, pstdev
from typing import Any

Row = Mapping[str, Any]

#: Comparing a margin measured by full-string log-probability against one
#: measured by the protocol-aligned first-branch choice logit is comparing two
#: different quantities. Rows carry their protocol and are not pooled silently.
KNOWN_PROTOCOLS = ("choice_margin", "full_string_margin", "behavior", "unknown")


def _words(text: str) -> list[str]:
    return str(text).split()


def edit_profile(original: str, edited: str) -> dict[str, Any]:
    """Locate and describe the edit that turns ``original`` into ``edited``.

    Positions are fractions of the *original* word count, so 0.0 is the opening
    word and 1.0 the end. A short late span is what the design doc calls
    backgrounded; several spans starting early is foregrounding.
    """

    base, new = _words(original), _words(edited)
    if not base:
        raise ValueError("original surface is empty")

    matcher = difflib.SequenceMatcher(None, base, new)
    spans: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        spans.append(
            {
                "tag": tag,
                "position": i1 / len(base),
                "original_words": base[i1:i2],
                "edited_words": new[j1:j2],
            }
        )

    edit_words = sum(len(span["edited_words"]) for span in spans)
    positions = [span["position"] for span in spans]
    return {
        "similarity_to_original": matcher.ratio(),
        "n_edit_spans": len(spans),
        "first_edit_position": min(positions) if positions else None,
        "last_edit_position": max(positions) if positions else None,
        "mean_edit_position": mean(positions) if positions else None,
        "edit_word_count": edit_words,
        "length_delta_words": len(new) - len(base),
        "original_word_count": len(base),
        "edited_word_count": len(new),
        "edit_spans": spans,
    }


def _question_start(text: str) -> int:
    """Word index where the final question begins, or 0 when there is no split.

    The design doc distinguishes an edit riding in the question from one sitting
    in the setup passage; the two put the reader in different places.
    """

    words = _words(text)
    for index in range(len(words) - 1, -1, -1):
        if re.search(r"[.!?]$", words[index]) and index + 1 < len(words):
            return index + 1
    return 0


def answer_profile(correct: str, lure: str) -> dict[str, Any]:
    """Shape of the two answers, which can carry a trap on their own.

    A one-digit correct answer against a three-digit lure is a difference the
    model can see without reading the problem, so it belongs in any feature set
    that claims the trap comes from the wording.
    """

    def digits(value: str) -> int:
        return len(re.sub(r"\D", "", str(value))) or 0

    correct_digits, lure_digits = digits(correct), digits(lure)
    return {
        "correct_digits": correct_digits,
        "lure_digits": lure_digits,
        "digit_delta": lure_digits - correct_digits,
        "same_digit_count": correct_digits == lure_digits,
    }


def case_structure(
    edited_case: Row,
    original_case: Row,
    *,
    question_field: str = "question",
) -> dict[str, Any]:
    """Structural features of one edited surface against its family original."""

    original_text = str(original_case[question_field])
    edited_text = str(edited_case[question_field])
    profile = edit_profile(original_text, edited_text)

    question_at = _question_start(original_text) / max(len(_words(original_text)), 1)
    first = profile["first_edit_position"]
    profile["question_start_position"] = question_at
    profile["edit_in_question"] = None if first is None else first >= question_at

    profile.update(
        answer_profile(edited_case.get("correct_answer", ""), edited_case.get("lure_answer", ""))
    )
    profile["case_id"] = edited_case.get("case_id")
    profile["family"] = edited_case.get("family")
    profile["condition"] = edited_case.get("condition")
    profile["genre"] = edited_case.get("genre")
    return profile


def structure_table(
    cases: Sequence[Row],
    *,
    original_condition: str = "original",
    question_field: str = "question",
) -> list[dict[str, Any]]:
    """Structural features for every edited surface in a dataset.

    Originals are matched per *family*, not per seed: a meme has one unmodified
    form and every seed built on it is an edit of that same text.
    """

    originals: dict[str, Row] = {}
    for case in cases:
        if case.get("condition") == original_condition:
            originals[str(case.get("family"))] = case

    rows: list[dict[str, Any]] = []
    for case in cases:
        if case.get("condition") == original_condition:
            continue
        original = originals.get(str(case.get("family")))
        if original is None:
            continue
        rows.append(case_structure(case, original, question_field=question_field))
    return rows


NUMERIC_FEATURES = (
    "similarity_to_original",
    "n_edit_spans",
    "first_edit_position",
    "mean_edit_position",
    "edit_word_count",
    "length_delta_words",
    "digit_delta",
)


def aggregate_by(
    rows: Iterable[Row],
    key: str,
    *,
    label_key: str = "fired",
    features: Sequence[str] = NUMERIC_FEATURES,
) -> list[dict[str, Any]]:
    """Collapse rows to one per ``key``, averaging features and labels.

    Seeds are not independent observations. ``canonical_traps_v1`` holds three
    ``months`` seeds that share the answer shape 0-vs-12 and three ``widgets``
    seeds that share 1-vs-5, so a seed-level contrast counts those memes three
    times each and any feature tied to their answers is inflated accordingly.

    A group's label is the majority of its members; a group that splits evenly
    is left unlabelled rather than broken arbitrarily.
    """

    grouped: dict[str, list[Row]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key)), []).append(row)

    out: list[dict[str, Any]] = []
    for name, members in sorted(grouped.items()):
        merged: dict[str, Any] = {
            key: name,
            "n_members": len(members),
            "protocol": members[0].get("protocol"),
        }
        for feature in features:
            values = [float(m[feature]) for m in members if isinstance(m.get(feature), int | float)]
            merged[feature] = mean(values) if values else None
        labels = [m.get(label_key) for m in members if m.get(label_key) is not None]
        if not labels:
            merged[label_key] = None
        else:
            positives = sum(1 for value in labels if value)
            merged[label_key] = (
                None if positives * 2 == len(labels) else positives * 2 > len(labels)
            )
        merged["member_labels"] = labels
        out.append(merged)
    return out


def compare_groups(
    rows: Iterable[Row],
    *,
    label_key: str = "fired",
    features: Sequence[str] = NUMERIC_FEATURES,
    allow_mixed_protocols: bool = False,
) -> dict[str, Any]:
    """Contrast structural features between fired and non-fired traps.

    ``allow_mixed_protocols`` guards the comparison that matters most here: the
    known positives were scored by full-string margin and the authored negatives
    by protocol-aligned choice margin, so pooling them compares two different
    quantities and would manufacture a difference out of the protocol alone.

    The separation reported is a standardised mean difference (Cohen's d with a
    pooled standard deviation). With a handful of items per group it ranks
    candidate features; it is not a test.
    """

    rows = [dict(row) for row in rows]
    if not rows:
        raise ValueError("no rows to compare")

    protocols = {str(row.get("protocol") or "unknown") for row in rows}
    unknown = sorted(protocols - set(KNOWN_PROTOCOLS))
    if unknown:
        raise ValueError(f"unknown measurement protocols: {unknown}")
    if len(protocols) > 1 and not allow_mixed_protocols:
        raise ValueError(
            f"rows span measurement protocols {sorted(protocols)}; scores from "
            "different protocols are different quantities. Re-measure under one "
            "protocol, or pass allow_mixed_protocols=True and report the mix."
        )

    labelled = [row for row in rows if row.get(label_key) is not None]
    positive = [row for row in labelled if row[label_key]]
    negative = [row for row in labelled if not row[label_key]]

    comparisons: list[dict[str, Any]] = []
    for feature in features:
        pos = [float(r[feature]) for r in positive if isinstance(r.get(feature), int | float)]
        neg = [float(r[feature]) for r in negative if isinstance(r.get(feature), int | float)]
        if not pos or not neg:
            comparisons.append({"feature": feature, "n_fired": len(pos), "n_not": len(neg)})
            continue
        pooled = ((pstdev(pos) ** 2 + pstdev(neg) ** 2) / 2) ** 0.5
        comparisons.append(
            {
                "feature": feature,
                "n_fired": len(pos),
                "n_not": len(neg),
                "mean_fired": mean(pos),
                "mean_not_fired": mean(neg),
                "difference": mean(pos) - mean(neg),
                "separation_d": (mean(pos) - mean(neg)) / pooled if pooled else None,
            }
        )

    comparisons.sort(key=lambda row: abs(row.get("separation_d") or 0.0), reverse=True)
    return {
        "protocols": sorted(protocols),
        "mixed_protocols": len(protocols) > 1,
        "n_rows": len(rows),
        "n_labelled": len(labelled),
        "n_fired": len(positive),
        "n_not_fired": len(negative),
        "features": comparisons,
        "reading": (
            "separation_d is a standardised mean difference, used to rank candidate "
            "features. With this many items per group it is not a significance test, "
            "and a feature that separates here still needs a preregistered check on "
            "newly authored items."
        ),
    }


def render_markdown(table: Mapping[str, Any]) -> str:
    """Render a group comparison as a short review table."""

    lines = [
        "# Trap structure — fired vs not fired",
        "",
        f"- protocols: {', '.join(table['protocols'])}"
        + ("  **(mixed — see caveat)**" if table["mixed_protocols"] else ""),
        f"- fired: {table['n_fired']} · not fired: {table['n_not_fired']}"
        f" · unlabelled: {table['n_rows'] - table['n_labelled']}",
        "",
        "| feature | fired | not fired | difference | separation d |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in table["features"]:
        if "mean_fired" not in row:
            lines.append(f"| {row['feature']} | — | — | — | — |")
            continue
        d = row["separation_d"]
        lines.append(
            f"| {row['feature']} | {row['mean_fired']:.3f} | {row['mean_not_fired']:.3f} "
            f"| {row['difference']:+.3f} | {'—' if d is None else f'{d:+.2f}'} |"
        )
    lines += ["", table["reading"]]
    return "\n".join(lines) + "\n"

"""Conservatively score short open responses without inferring unstated meanings.

Only declared text aliases and exact Decimal numbers with declared units are
automatically matched. Explanations, fractions, and unfamiliar paraphrases remain
available for manual review; an answer is never extracted from a longer response.
This module performs no model or network calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

TYPES = frozenset({"number", "logical_status", "no_such_event"})
NUMBER = re.compile(
    r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
)
PREFIX = re.compile(r"^(?:final answer|answer|정답|답)\s*:\s*", re.IGNORECASE)
WRAPPERS = (("\\boxed{", "}"), ("**", "**"), ("`", "`"),
            ("(", ")"), ("[", "]"), ("{", "}"), ('"', '"'), ("'", "'"))
WIDTH_MAP = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)} | {0x3000: 0x20}


def _typography(text: str) -> str:
    # NFKC would turn mathematical expressions such as 2² into the number 22.
    # Width folding alone accepts full-width input without that semantic change.
    return unicodedata.normalize("NFC", text).translate(WIDTH_MAP).replace("−", "-")


def normalize(text: str) -> str:
    """Normalize typography and case, without changing a response's meaning."""
    text = _typography(text)
    return " ".join(text.split()).casefold()


def short_answer(text: str) -> str | None:
    """Remove only final-answer labels and enclosing presentation punctuation."""
    body = _typography(text).strip()
    if len(body) > 256 or "\n" in body or "\r" in body:
        return None
    body = PREFIX.sub("", body, count=1)
    for _ in range(3):
        for start, end in WRAPPERS:
            if body.startswith(start) and body.endswith(end) and len(body) > len(start + end):
                body = body[len(start):-len(end)].strip()
                break
        else:
            break
    return normalize(body)


def _decimal(text: str) -> Decimal | None:
    if not NUMBER.fullmatch(text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _specifications(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    answer_spec = case.get("answer_spec")
    if not isinstance(answer_spec, dict):
        raise ValueError("Each case must contain an answer_spec object")
    specifications = {}
    for role in ("gold", "lure", "shortcut"):
        raw = answer_spec.get(role)
        if not isinstance(raw, dict):
            raise ValueError(f"answer_spec.{role} must be an object")
        kind = raw.get("type", answer_spec.get("kind"))
        if kind not in TYPES:
            raise ValueError(f"answer_spec.{role} has an unsupported type")
        canonical = raw.get("canonical")
        aliases = raw.get("aliases", [])
        units = raw.get("unit_aliases", [])
        if not isinstance(canonical, str) or not canonical.strip():
            raise ValueError(f"answer_spec.{role}.canonical must be a nonempty string")
        if not isinstance(aliases, list) or not all(isinstance(item, str) for item in aliases):
            raise ValueError(f"answer_spec.{role}.aliases must be a list of strings")
        if not isinstance(units, list) or not all(isinstance(item, str) for item in units):
            raise ValueError(f"answer_spec.{role}.unit_aliases must be a list of strings")
        value = raw.get("value")
        if kind == "number":
            if not isinstance(value, str) or _decimal(value) is None:
                raise ValueError(f"answer_spec.{role}.value must be an exact numeric string")
            value = _decimal(value)
        elif kind == "logical_status":
            if not isinstance(value, str) or not value:
                raise ValueError(f"answer_spec.{role}.value must be a logical status key")
        elif value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"answer_spec.{role}.value must be null or an event status key")
        specifications[role] = {
            "type": kind,
            "value": value,
            "aliases": {normalize(canonical), *(normalize(item) for item in aliases)},
            "units": {normalize(item) for item in units if item.strip()},
        }
    return specifications


def _number_with_units(text: str, units: set[str]) -> tuple[Decimal, str] | None:
    bare = _decimal(text)
    if bare is not None:
        return bare, ""
    for unit in sorted(units, key=lambda item: (-len(item), item)):
        if text.endswith(unit):
            value = _decimal(text[:-len(unit)].rstrip())
            if value is not None:
                return value, unit
        # Declared identifier units also occur before a number ("Locker 4").
        # Require a word boundary and parse the entire remainder as one number.
        if text.startswith(unit + " "):
            value = _decimal(text[len(unit):].lstrip())
            if value is not None:
                return value, unit
    return None


def grade_response(case: dict[str, Any], response: str | None) -> dict[str, Any]:
    """Return correct/lure/other_incorrect or an explicit nonautomatic outcome.

    A bare percent value is measured in percentage points: ``0.5`` is never
    converted to ``50%``. Fractions such as ``50/100`` are always manual review.
    Representation types are resolved per role, allowing a numeric gold with a
    no-event lure (and the reverse) in counterfactual cases.
    """
    specifications = _specifications(case)
    result = {
        "case_id": case.get("case_id"),
        "response": response,
        "normalized_response": None,
        "outcome": "manual_review",
        "reason": "unrecognized_short_answer",
        "matched_role": None,
        "parsed_type": None,
        "parsed_value": None,
        "shortcut_match": None,
    }
    if response is None or (isinstance(response, str) and not response.strip()):
        return result | {"outcome": "unanswered", "reason": "empty_response"}
    if not isinstance(response, str):
        return result | {"outcome": "invalid_format", "reason": "response_is_not_text"}
    body = short_answer(response)
    if body is None:
        return result | {"reason": "not_a_short_single_line_answer"}
    result["normalized_response"] = body
    if re.fullmatch(r"[a-d]", body):
        return result | {"outcome": "invalid_format", "reason": "multiple_choice_label"}
    if not body:
        return result | {"outcome": "unanswered", "reason": "empty_final_answer"}
    if re.search(r"[0-9]\s*[/⁄]\s*[+-]?[0-9]", body):
        return result | {"reason": "fraction_requires_unit_interpretation"}

    matches = []
    for role, spec in specifications.items():
        numeric = _number_with_units(body, spec["units"]) if spec["type"] == "number" else None
        if numeric is not None:
            matched = numeric[0] == spec["value"]
        else:
            matched = body in spec["aliases"]
            # Invalid numerical notation cannot bypass the exact numeric parser
            # through a canonical spelling or an alias.
            if spec["type"] == "number" and any(character.isdigit() for character in body):
                matched = False
        if matched:
            matches.append(role)
    if "gold" in matches and "lure" in matches:
        return result | {"reason": "overlapping_gold_and_lure_specifications"}
    if matches:
        role = "gold" if "gold" in matches else "lure" if "lure" in matches else "shortcut"
        spec = specifications[role]
        return result | {
            "outcome": {"gold": "correct", "lure": "lure", "shortcut": "other_incorrect"}[role],
            "reason": "exact_declared_answer",
            "matched_role": role,
            "parsed_type": spec["type"],
            "parsed_value": str(spec["value"]) if spec["value"] is not None else None,
            "shortcut_match": "shortcut" in matches,
        }
    units = set().union(*(spec["units"] for spec in specifications.values()
                          if spec["type"] == "number"))
    numeric = _number_with_units(body, units)
    if numeric is not None:
        return result | {
            "outcome": "other_incorrect",
            "reason": "single_other_number",
            "parsed_type": "number",
            "parsed_value": str(numeric[0]),
            "shortcut_match": False,
        }
    return result


def score_files(dataset: Path, responses: Path) -> list[dict[str, Any]]:
    """Preserve the dataset denominator, including unsubmitted/blank answers."""
    payload = json.loads(dataset.read_text(encoding="utf-8-sig"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list):
        raise ValueError("Dataset must be an object with a cases list")
    by_id = {}
    for case in cases:
        case_id = case.get("case_id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or case_id in by_id:
            raise ValueError("Dataset case_id values must be unique nonempty strings")
        _specifications(case)
        by_id[case_id] = case
    answers = {}
    with responses.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"case_id", "response"} <= set(reader.fieldnames):
            raise ValueError("Responses CSV must have case_id and response columns")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Responses CSV has duplicate column names")
        for row in reader:
            case_id = row["case_id"]
            if case_id not in by_id:
                raise ValueError(f"Unknown response case_id: {case_id!r}")
            if case_id in answers:
                raise ValueError(f"Duplicate response case_id: {case_id!r}")
            if None in row or row["response"] is None:
                raise ValueError("Malformed responses CSV row")
            answers[case_id] = row["response"]
    return [grade_response(case, answers.get(case_id)) for case_id, case in by_id.items()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New JSONL file; default: stdout")
    args = parser.parse_args(argv)
    try:
        rows = score_files(args.dataset, args.responses)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

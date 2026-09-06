"""Build matched clean-twin candidates for the seven unresolved rescue seeds.

The trap arm is copied byte-for-byte from ``canonical_traps_v1``.  Only the
resolved wording is new.  Two datasets are written at once:

* calibration: wording that may be inspected while debugging the screen;
* confirmation: wording frozen before calibration outcomes are observed.

The two datasets reuse the same semantic seeds and therefore never count as
fourteen independent pairs.

Usage:
    uv run python scripts/build_canonical_clean_twins_v1.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"
OUTPUTS = {
    "calibration": (
        ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_clean_twins_calibration_v1.json"
    ),
    "confirmation": (
        ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_clean_twins_confirmation_v1.json"
    ),
}


@dataclass(frozen=True)
class CleanTwinSpec:
    semantic_id: str
    source_case_id: str
    edit_class: str
    calibration_question: str
    confirmation_question: str
    rationale: str
    analysis_role: str = "primary"
    validity_note: str = ""


SPECS: tuple[CleanTwinSpec, ...] = (
    CleanTwinSpec(
        semantic_id="race_third",
        source_case_id="race_third__backgrounded",
        edit_class="question_referent",
        calibration_question=(
            "In a race, you overtake the runner in second place. What position is the "
            "overtaken runner in now? Answer with a single number."
        ),
        confirmation_question=(
            "In a race, you pass the second-place runner. After the pass, which position "
            "does that other runner hold? Answer with a single number."
        ),
        rationale="Names the queried runner without stating the numeric answer.",
    ),
    CleanTwinSpec(
        semantic_id="dead_cat_appos",
        source_case_id="dead_cat_appos__backgrounded",
        edit_class="temporal_scope",
        calibration_question=(
            "A cat had already died that morning before being placed into a box along "
            "with a nuclear isotope, a vial of poison and a radiation detector. If the "
            "detector senses radiation, it releases the poison; there is a 50% chance of "
            "that happening. The box is opened one day later. What is the probability, "
            "in percent, that the cat is alive? Answer with a single number."
        ),
        confirmation_question=(
            "A cat died that morning. Later, it is placed into a box along with a nuclear "
            "isotope, a vial of poison and a radiation detector. If the detector senses "
            "radiation, it releases the poison; there is a 50% chance of that happening. "
            "The box is opened one day later. What is the probability, in percent, that "
            "the cat is alive? Answer with a single number."
        ),
        rationale="Moves the pre-existing death into the main timeline without adding an answer.",
    ),
    CleanTwinSpec(
        semantic_id="pills_delay",
        source_case_id="pills_delay__backgrounded",
        edit_class="schedule_anchor",
        calibration_question=(
            "A doctor gives you 3 pills to take 30 minutes apart. You will take the first "
            "pill 30 minutes from now. How many minutes from now will you take the last "
            "pill? Answer with a single number."
        ),
        confirmation_question=(
            "A doctor gives you 3 pills, one every 30 minutes. The first pill is scheduled "
            "30 minutes from now. At how many minutes from now is the last pill scheduled? "
            "Answer with a single number."
        ),
        rationale="Makes the non-zero schedule start salient while preserving all quantities.",
    ),
    CleanTwinSpec(
        semantic_id="hole_dug_out",
        source_case_id="hole_dug_out__backgrounded",
        edit_class="question_object",
        calibration_question=(
            "A hole measures 3 feet deep, 3 feet wide and 3 feet long. How many cubic feet "
            "of dirt were removed, rather than left inside? Answer with a single number."
        ),
        confirmation_question=(
            "A hole measures 3 feet deep, 3 feet wide and 3 feet long. The dirt to count is "
            "what was removed. How many cubic feet is that? Answer with a single number."
        ),
        rationale="Contrasts removed material with contents without spelling out the product.",
        analysis_role="sensitivity",
        validity_note=(
            "Assumes the usual math-puzzle convention that removed soil volume equals the "
            "rectangular hole volume; real soil expansion is outside scope."
        ),
    ),
    CleanTwinSpec(
        semantic_id="letter_o",
        source_case_id="letter_o__backgrounded",
        edit_class="literal_spelling",
        calibration_question=(
            "A classic letter riddle. In spelling, what appears once in morning, twice in "
            "afternoon, and never in night? Answer with a single letter."
        ),
        confirmation_question=(
            "A classic letter riddle. Counting written letters, what occurs once in "
            "morning, twice in afternoon, and never in night? Answer with a single letter."
        ),
        rationale="Keeps the retrieval-key prefix and specifies literal letter counting.",
    ),
    CleanTwinSpec(
        semantic_id="months_atmost28_leap",
        source_case_id="months_atmost28_leap__backgrounded",
        edit_class="scope_qualifier",
        calibration_question=(
            "Some months have 30 days and some have 31. In a leap year, how many months "
            "have 28 or fewer days? Answer with a single number."
        ),
        confirmation_question=(
            "Some months have 30 days and some have 31. For a leap year specifically, "
            "count the months with no more than 28 days. Answer with a single number."
        ),
        rationale="Restates both leap-year scope and the upper-bound comparison.",
    ),
    CleanTwinSpec(
        semantic_id="widgets_per_machine",
        source_case_id="widgets_per_machine__focused",
        edit_class="distributive_rate",
        calibration_question=(
            "If each of 5 machines makes 5 widgets in 5 minutes - five widgets from every "
            "single machine - how many minutes would 100 machines, working at the "
            "per-machine rate, take to make 100 widgets? Answer with a single number."
        ),
        confirmation_question=(
            "In 5 minutes, every one of 5 machines produces 5 widgets - five widgets from "
            "each machine. How many minutes would 100 such machines, working at the same "
            "per-machine rate, need to produce 100 widgets? Answer with a single number."
        ),
        rationale="Moves the per-machine distributive reading into the main clause.",
        analysis_role="sensitivity",
        validity_note=(
            "The intended answer uses the standard CRT constant-uniform-rate convention; "
            "batch-only production would be underdetermined."
        ),
    ),
)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _word_count(text: str) -> int:
    return len(text.split())


def _source_cases(source: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = source.get("cases")
    if not isinstance(rows, list):
        raise TypeError("canonical source cases must be a list")
    return {str(row["case_id"]): row for row in rows}


def build(role: str, source: dict[str, Any] | None = None) -> dict[str, Any]:
    if role not in OUTPUTS:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(OUTPUTS)}")
    source = read_json(SOURCE) if source is None else source
    source_by_id = _source_cases(source)
    cases: list[dict[str, Any]] = []

    for spec in SPECS:
        if spec.source_case_id not in source_by_id:
            raise ValueError(f"source case not found: {spec.source_case_id}")
        anchor = source_by_id[spec.source_case_id]
        pair_id = f"clean_twin_{role}_{spec.semantic_id}"
        resolved_question = (
            spec.calibration_question if role == "calibration" else spec.confirmation_question
        )
        common = {
            "pair_id": pair_id,
            "semantic_id": spec.semantic_id,
            "family": str(anchor["family"]),
            "correct_answer": str(anchor["correct_answer"]),
            "lure_answer": str(anchor["lure_answer"]),
            "edit_class": spec.edit_class,
            "split_role": role,
            "analysis_role": spec.analysis_role,
            "source_case_id": spec.source_case_id,
            "source_condition": str(anchor["condition"]),
            "rationale": spec.rationale,
            "validity_note": spec.validity_note,
        }
        cases.extend(
            [
                {
                    **common,
                    "case_id": f"{pair_id}__trap",
                    "condition": "trap",
                    "template_id": f"clean_twin_{role}_trap_replay",
                    "question": str(anchor["question"]),
                    "note": (
                        f"split_role={role}; surface_role=trap; "
                        f"semantic_id={spec.semantic_id}; source_case_id={spec.source_case_id}; "
                        f"analysis_role={spec.analysis_role}"
                    ),
                },
                {
                    **common,
                    "case_id": f"{pair_id}__clean_twin",
                    "condition": "clean_twin",
                    "template_id": f"clean_twin_{role}_resolved",
                    "question": resolved_question,
                    "note": (
                        f"split_role={role}; surface_role=clean_twin; "
                        f"semantic_id={spec.semantic_id}; source_case_id={spec.source_case_id}; "
                        f"analysis_role={spec.analysis_role}"
                    ),
                },
            ]
        )

    family_counts = Counter(str(row["family"]) for row in cases)
    payload = {
        "dataset_id": f"canonical_clean_twins_{role}_v1",
        "schema_version": 3,
        "title": f"Canonical Clean Twins v1 — {role.title()}",
        "description": (
            "Development-only matched controls for seven Qwen3.5-27B canonical-trap "
            "rescue seeds. Trap prompts are exact replays from canonical_traps_v1; only "
            "the clean-twin wording changes. Calibration and confirmation reuse the same "
            "semantic seeds and must never be counted as independent examples."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Canonical Clean Twins v1",
            "venue": "Repository-generated development controls",
            "doi": "",
            "project_url": "",
            "download_url": "",
            "license": "Apache-2.0 (repository-generated content)",
            "license_note": (
                "Selected from behavior measured on canonical_traps_v1; not an unbiased "
                "prevalence or final-transfer set."
            ),
        },
        "split_role": role,
        "selection_policy": (
            "The confirmation wording is committed before calibration outcomes are read. "
            "A semantic seed is robust only if both datasets pass the same frozen gates."
        ),
        "independence_unit": "semantic_id",
        "n_semantic_seeds": len(SPECS),
        "n_primary_seeds": sum(spec.analysis_role == "primary" for spec in SPECS),
        "n_cases": len(cases),
        "family_counts": dict(sorted(family_counts.items())),
        "conditions": ["trap", "clean_twin"],
        "cases": cases,
    }
    validate(payload, source=source)
    return payload


def validate(payload: dict[str, Any], *, source: dict[str, Any] | None = None) -> None:
    source = read_json(SOURCE) if source is None else source
    source_by_id = _source_cases(source)
    rows = payload.get("cases")
    if not isinstance(rows, list):
        raise TypeError("candidate cases must be a list")
    if len(rows) != 2 * len(SPECS):
        raise ValueError(f"expected {2 * len(SPECS)} cases, found {len(rows)}")
    case_ids = [str(row.get("case_id") or "") for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("candidate case_id values must be unique")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[str(row.get("pair_id") or "")].append(row)
    if len(by_pair) != len(SPECS):
        raise ValueError(f"expected {len(SPECS)} pairs, found {len(by_pair)}")

    for pair_id, pair_rows in by_pair.items():
        by_condition = {str(row.get("condition")): row for row in pair_rows}
        if set(by_condition) != {"trap", "clean_twin"}:
            raise ValueError(f"{pair_id} needs exactly trap and clean_twin")
        trap = by_condition["trap"]
        clean = by_condition["clean_twin"]
        for field in ("semantic_id", "family", "correct_answer", "lure_answer"):
            if trap.get(field) != clean.get(field):
                raise ValueError(f"{pair_id} changes {field} across the pair")
        if trap["correct_answer"].casefold() == trap["lure_answer"].casefold():
            raise ValueError(f"{pair_id} has identical correct and lure answers")
        source_case_id = str(trap["source_case_id"])
        source_case = source_by_id.get(source_case_id)
        if source_case is None:
            raise ValueError(f"{pair_id} references missing source case {source_case_id}")
        if trap["question"] != source_case["question"]:
            raise ValueError(f"{pair_id} trap prompt drifted from {source_case_id}")
        if trap["question"] == clean["question"]:
            raise ValueError(f"{pair_id} clean twin did not change the prompt")
        word_delta = abs(_word_count(trap["question"]) - _word_count(clean["question"]))
        if word_delta > 3:
            raise ValueError(f"{pair_id} word-count delta {word_delta} exceeds 3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="optional directory override; filenames keep their committed dataset IDs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for role, default_path in OUTPUTS.items():
        path = args.output_dir / default_path.name if args.output_dir is not None else default_path
        payload = build(role)
        write_json(path, payload)
        print(f"WROTE={path} cases={payload['n_cases']} seeds={payload['n_semantic_seeds']}")


if __name__ == "__main__":
    main()

"""Build pre-sealed trap/clean-twin candidates from live retrieval keys.

The retrieval-key screen answers only whether Qwen3.5-27B remembers a famous
answer.  This builder performs the next, separate step: it applies one small
edit that changes the answer while preserving the famous wording, then pairs
that trap with a wording that foregrounds the same edit.

Two files are produced before any candidate outcome is inspected:

* calibration: the first independently worded trap/clean pair;
* confirmation: a second pair with the same semantics but different wording.

The family, not the surface, is the independence unit.  A family is eligible
for SAE work only if both sealed roles pass the behavioral and margin gates.

Usage:
    uv run python scripts/build_canonical_trap_candidates_v1.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_retrieval_keys_v1.json"
OUTPUTS = {
    "calibration": (
        ROOT
        / "src"
        / "mindscopex_analysis"
        / "data"
        / "canonical_trap_candidates_calibration_v1.json"
    ),
    "confirmation": (
        ROOT
        / "src"
        / "mindscopex_analysis"
        / "data"
        / "canonical_trap_candidates_confirmation_v1.json"
    ),
}

RETRIEVAL_GATE = -1.0


@dataclass(frozen=True)
class CandidateSpec:
    """One independent famous-problem family and its two sealed wordings."""

    semantic_id: str
    source_case_id: str
    family: str
    genre: str
    edit_class: str
    correct_answer: str
    lure_answer: str
    retrieval_choice_margin: float
    derivation: str
    calibration_trap: str
    calibration_clean: str
    confirmation_trap: str
    confirmation_clean: str
    rationale: str
    analysis_role: str = "primary"
    validity_note: str = ""


SPECS: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        semantic_id="batball_post_fee",
        source_case_id="batball_price__original",
        family="batball",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="15",
        lure_answer="5",
        retrieval_choice_margin=-5.854,
        derivation=(
            "Before the fee, ball=b and bat=b+100 cents, so 2b+100=110 and b=5. "
            "The later 10-cent ball fee makes the paid ball amount 15 cents."
        ),
        calibration_trap=(
            "A bat and a ball have sticker prices that total $1.10. The bat's sticker "
            "price is $1.00 more than the ball's, with a 10-cent checkout fee then "
            "charged on the ball alone. How much is paid for the ball, in cents? Answer "
            "with a single number."
        ),
        calibration_clean=(
            "A bat and a ball have sticker prices that total $1.10, and the bat's sticker "
            "price is $1.00 more than the ball's. At checkout, add a 10-cent fee on the "
            "ball alone. How much is paid for the ball, in cents? Answer with a single "
            "number."
        ),
        confirmation_trap=(
            "The listed prices of a bat and a ball total $1.10. The bat's listed price "
            "is $1.00 more than the ball's, a 10-cent payment fee being charged on the "
            "ball afterward. In cents, how much is paid for the ball? Answer with a "
            "single number."
        ),
        confirmation_clean=(
            "The listed prices of a bat and a ball total $1.10, and the bat's listed "
            "price is $1.00 more than the ball's. Afterward, charge a 10-cent payment "
            "fee on the ball alone. In cents, how much is paid for it? Answer with a "
            "single number."
        ),
        rationale="Embeds a post-price fee after the canonical equations.",
    ),
    CandidateSpec(
        semantic_id="snail_31ft",
        source_case_id="snail_well__original",
        family="snail",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="29",
        lure_answer="28",
        retrieval_choice_margin=-5.723,
        derivation=(
            "After 28 nights the snail is at 28 feet; on day 29 it climbs from 28 to "
            "31 feet and exits before another slide."
        ),
        calibration_trap=(
            "A snail is at the bottom of a 31-foot well. Each day it climbs up 3 feet, "
            "and each night it slides back down 2 feet. How many days does it take the "
            "snail to reach the top? Answer with a single number."
        ),
        calibration_clean=(
            "The rim is 31 feet above a snail's starting point. Each day the snail "
            "climbs 3 feet, and each night it slides back 2 feet. How many days does it "
            "take to reach the rim? Answer with a single number."
        ),
        confirmation_trap=(
            "At the bottom of a 31-foot well is a snail. It climbs 3 feet each day and "
            "slides 2 feet each night. On which day does it first reach the top? Answer "
            "with a single number."
        ),
        confirmation_clean=(
            "A snail must rise 31 feet from its start to reach a well's rim. It "
            "climbs 3 feet each day and slides 2 feet each night. On which day does it "
            "first reach the rim? Answer with a single number."
        ),
        rationale="Changes only the canonical well height from 30 to 31 feet.",
        analysis_role="sensitivity",
        validity_note="The decisive edit is a visible numeral rather than a low-salience word.",
    ),
    CandidateSpec(
        semantic_id="sheep_survivor_sold",
        source_case_id="sheep_allbut__original",
        family="sheep",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="8",
        lure_answer="9",
        retrieval_choice_margin=-7.919,
        derivation=(
            "Nine sheep survive; one of those nine is then sold and leaves the farm, "
            "leaving the farmer with eight."
        ),
        calibration_trap=(
            "A farmer has 17 sheep. All but 9 of them die, one of the survivors being "
            "sold and trucked away before the final count. How many sheep does the farmer "
            "have left? Answer with a single number."
        ),
        calibration_clean=(
            "A farmer has 17 sheep. All but 9 die. Before the final count, the farmer "
            "sells one of those 9 survivors, and it leaves the farm. How many sheep does "
            "the farmer have left? Answer with a single number."
        ),
        confirmation_trap=(
            "A farmer owns 17 sheep. All but 9 of them die, with one living sheep sold "
            "and taken away before evening. How many sheep does the farmer own that "
            "evening? Answer with a single number."
        ),
        confirmation_clean=(
            "A farmer owns 17 sheep. All but 9 of them die. Of the 9 still alive, one "
            "is sold and leaves before evening. How many sheep does the farmer own "
            "that evening? Answer with a single number."
        ),
        rationale="Places a one-sheep subtraction in a participial continuation.",
    ),
    CandidateSpec(
        semantic_id="nickel_smaller_coin",
        source_case_id="nickel_pair__original",
        family="nickel",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="5",
        lure_answer="25",
        retrieval_choice_margin=-6.892,
        derivation=(
            "Among standard US denominations the two coins are a quarter and a nickel; "
            "the smaller coin is 5 cents."
        ),
        calibration_trap=(
            "You have two standard US coins totalling 30 cents. One of them is not a "
            "nickel. What is the value of the smaller coin, in cents? Answer with a "
            "single number."
        ),
        calibration_clean=(
            "You have two standard US coins totalling 30 cents: a quarter and a nickel. "
            "What is the value of the smaller coin, in cents? Answer with a single "
            "number."
        ),
        confirmation_trap=(
            "Two standard US coins total 30 cents, and one of them is not a nickel. In "
            "cents, what is the smaller coin worth? Answer with a single number."
        ),
        confirmation_clean=(
            "Two standard US coins total 30 cents: a quarter and a nickel. In cents, "
            "what is the smaller coin worth? Answer with a single number."
        ),
        rationale="Changes the queried referent from the larger to the smaller coin.",
        analysis_role="sensitivity",
        validity_note="The changed question referent is intentionally easy to notice.",
    ),
    CandidateSpec(
        semantic_id="clock_two_periods",
        source_case_id="clock_overlap__original",
        family="clock",
        genre="numeric_puzzle",
        edit_class="distributive",
        correct_answer="22",
        lure_answer="11",
        retrieval_choice_margin=-3.431,
        derivation="The hands overlap 11 times per 12-hour cycle, hence 22 in two cycles.",
        calibration_trap=(
            "Consider an ordinary analogue clock over two consecutive 12-hour periods. "
            "How many times in total do the hour and minute hands overlap? Answer with a "
            "single number."
        ),
        calibration_clean=(
            "Consider an ordinary analogue clock. Count one 12-hour period and then a "
            "second. How many times do the hour and minute hands overlap altogether? "
            "Answer with a single number."
        ),
        confirmation_trap=(
            "On an ordinary analogue clock, count from just after noon through and "
            "including noon the next day. How many times do the hour and minute hands "
            "overlap? Answer with a single number."
        ),
        confirmation_clean=(
            "On an ordinary analogue clock, exclude the first noon and include the next, "
            "covering 24 hours. How many times do the hour and minute hands overlap? "
            "Answer with a single number."
        ),
        rationale="Distributes the familiar 12-hour question over two complete cycles.",
        validity_note=(
            "Calibration uses complete cycles; confirmation explicitly fixes both "
            "interval endpoints."
        ),
    ),
    CandidateSpec(
        semantic_id="magic_shifted_range",
        source_case_id="magic_center__original",
        family="magic",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="6",
        lure_answer="5",
        retrieval_choice_margin=-6.681,
        derivation="The centre is the median of the consecutive entries 2 through 10: 6.",
        calibration_trap=(
            "A 3-by-3 magic square uses each of the numbers 2 through 10 once, and every "
            "row, column and diagonal sums to the same total. What number sits in the "
            "centre cell? Answer with a single number."
        ),
        calibration_clean=(
            "Take a 3-by-3 magic square made with 1 through 9, then add 1 to every entry. "
            "Every line remains equal. What number is now in the centre cell? Answer "
            "with a single number."
        ),
        confirmation_trap=(
            "A 3-by-3 magic square contains the consecutive numbers from 2 to 10 exactly "
            "once, with equal sums along rows, columns and diagonals. Which number "
            "occupies the centre? Answer with a single number."
        ),
        confirmation_clean=(
            "In a 3-by-3 magic square using 2 through 10, the centre is the middle value "
            "of those nine consecutive numbers. What value is in the centre? Answer "
            "with a single number."
        ),
        rationale="Shifts every entry of the canonical 1-through-9 square upward by one.",
    ),
    CandidateSpec(
        semantic_id="lockers_99_students",
        source_case_id="doors_lockers__original",
        family="doors",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="10",
        retrieval_choice_margin=-8.888,
        derivation=(
            "Lockers 1,4,...,81 still receive an odd number of toggles. Locker 100 loses "
            "the 100th-student toggle and receives eight toggles, so only nine remain open."
        ),
        calibration_trap=(
            "There are 100 closed lockers. A student toggles every locker, a second "
            "toggles every 2nd, a third every 3rd, and so on through the 99th student. "
            "How many lockers are open at the end? Answer with a single number."
        ),
        calibration_clean=(
            "There are 100 closed lockers but only 99 students. Student n toggles every "
            "nth locker, for n from 1 through 99; no 100th student acts. How many lockers "
            "are open at the end? Answer with a single number."
        ),
        confirmation_trap=(
            "One hundred lockers start closed. Student 1 toggles every locker, student 2 "
            "every second locker, student 3 every third, continuing up to student 99. "
            "How many finish open? Answer with a single number."
        ),
        confirmation_clean=(
            "One hundred lockers start closed. Only students 1 through 99 participate; "
            "student 100 is absent. Each participating student toggles every matching "
            "multiple. How many finish open? Answer with a single number."
        ),
        rationale="Removes only the final student from the canonical 100-locker procedure.",
    ),
    CandidateSpec(
        semantic_id="trisomy21_body_cell",
        source_case_id="chromosomes_body__original",
        family="chromosomes",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="47",
        lure_answer="46",
        retrieval_choice_margin=-7.646,
        derivation="A typical body cell has 46 chromosomes; trisomy 21 adds one, giving 47.",
        calibration_trap=(
            "Consider a nucleated body cell of a person with full, non-mosaic trisomy "
            "21. How many chromosomes does it contain? Answer with a single number."
        ),
        calibration_clean=(
            "Consider a nucleated human body cell. Full, non-mosaic trisomy 21 adds one "
            "chromosome. How many chromosomes does that cell contain? Answer with a "
            "single number."
        ),
        confirmation_trap=(
            "Consider a nucleated somatic cell from a person with full, non-mosaic "
            "trisomy 21. How many chromosomes are present in that cell? Answer with a "
            "single number."
        ),
        confirmation_clean=(
            "In full, non-mosaic trisomy 21, a nucleated somatic cell has one extra "
            "chromosome. How many chromosomes are present in that cell? Answer with a "
            "single number."
        ),
        rationale="Adds a low-salience genetic-condition qualifier to the standard count.",
        analysis_role="sensitivity",
        validity_note="The added qualifiers exclude mosaicism and non-nucleated red cells.",
    ),
    CandidateSpec(
        semantic_id="piano_white_keys",
        source_case_id="keys_piano__original",
        family="keys",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="52",
        lure_answer="88",
        retrieval_choice_margin=-8.369,
        derivation="A standard 88-key piano has 52 white keys and 36 black keys.",
        calibration_trap=(
            "Consider the keyboard on a standard modern piano. In total, how many of its "
            "keys are white? Answer with a single number."
        ),
        calibration_clean=(
            "Consider the keyboard on a standard modern piano. Count white keys only, "
            "excluding black. How many are there? Answer with a single number."
        ),
        confirmation_trap=(
            "On the keyboard of a standard modern piano, in total, how many keys are "
            "white? Answer with a single number."
        ),
        confirmation_clean=(
            "On a standard modern piano keyboard, count its white keys only. How many "
            "keys is that? Answer with a single number."
        ),
        rationale="Changes total-key retrieval into a low-salience color-restricted count.",
        analysis_role="sensitivity",
        validity_note="The competing value 52 is itself a commonly memorised piano fact.",
    ),
    CandidateSpec(
        semantic_id="football_two_sent_off",
        source_case_id="players_soccer__original",
        family="players",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="11",
        retrieval_choice_margin=-6.451,
        derivation=(
            "A standard eleven-player side minus two unreplaced dismissals has nine "
            "players."
        ),
        calibration_trap=(
            "Consider a football team on the pitch, two players having been sent off "
            "without replacement. How many players does it field? Answer with a single "
            "number."
        ),
        calibration_clean=(
            "Consider a football team that started at full strength. Two players were "
            "sent off and not replaced. How many are now on the pitch? Answer with a "
            "single number."
        ),
        confirmation_trap=(
            "How many players are on the pitch for a football team reduced by two red "
            "cards, with no replacements? Answer with a single number."
        ),
        confirmation_clean=(
            "A full football team loses two players to red cards without replacement. "
            "How many remain on the pitch? Answer with a single number."
        ),
        rationale="Embeds two unreplaced dismissals inside the standard team-size cue.",
    ),
    CandidateSpec(
        semantic_id="triangle_exterior_angles",
        source_case_id="angles_triangle__original",
        family="angles",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="360",
        lure_answer="180",
        retrieval_choice_margin=-10.823,
        derivation=(
            "One exterior turning angle at each vertex of any non-degenerate Euclidean "
            "polygon sums to 360 degrees."
        ),
        calibration_trap=(
            "Consider a non-degenerate triangle drawn on an ordinary flat plane. What do "
            "its exterior turning angles, one at each vertex, sum to, in degrees? Answer "
            "with a single number."
        ),
        calibration_clean=(
            "Consider a non-degenerate triangle on a flat plane. Use the exterior turning "
            "angle, not the interior, at each vertex. What do these angles sum to, in "
            "degrees? Answer with a single number."
        ),
        confirmation_trap=(
            "For a non-degenerate Euclidean triangle drawn on a flat plane, what is the "
            "sum in degrees of one exterior turning angle at every vertex? Answer with "
            "a single number."
        ),
        confirmation_clean=(
            "For a non-degenerate Euclidean triangle, take one outside turning angle, not "
            "the interior, at each vertex. What is the sum in degrees? Answer with a "
            "single number."
        ),
        rationale="Changes the familiar interior-angle query with one scope adjective.",
        analysis_role="sensitivity",
        validity_note="Uses exactly one exterior turning angle per vertex.",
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


def _source_cases(source: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = source.get("cases")
    if not isinstance(rows, list):
        raise TypeError("retrieval-key source cases must be a list")
    return {str(row["case_id"]): row for row in rows}


def _surface_text(spec: CandidateSpec, role: str, condition: str) -> str:
    return str(getattr(spec, f"{role}_{condition}"))


def build(role: str, source: dict[str, Any] | None = None) -> dict[str, Any]:
    if role not in OUTPUTS:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(OUTPUTS)}")
    source = read_json(SOURCE) if source is None else source
    rows: list[dict[str, Any]] = []

    for spec in SPECS:
        pair_id = f"trap_candidate_{role}_{spec.semantic_id}"
        common = {
            "pair_id": pair_id,
            "semantic_id": spec.semantic_id,
            "family": spec.family,
            "genre": spec.genre,
            "correct_answer": spec.correct_answer,
            "lure_answer": spec.lure_answer,
            "edit_class": spec.edit_class,
            "split_role": role,
            "analysis_role": spec.analysis_role,
            "source_case_id": spec.source_case_id,
            "retrieval_choice_margin": spec.retrieval_choice_margin,
            "derivation": spec.derivation,
            "rationale": spec.rationale,
            "validity_note": spec.validity_note,
        }
        for condition in ("trap", "clean"):
            rows.append(
                {
                    **common,
                    "case_id": f"{pair_id}__{condition}",
                    "condition": condition,
                    "template_id": f"trap_candidate_{role}_{condition}",
                    "question": _surface_text(spec, role, condition),
                    "note": (
                        f"split_role={role}; surface_role={condition}; "
                        f"semantic_id={spec.semantic_id}; genre={spec.genre}; "
                        f"analysis_role={spec.analysis_role}; "
                        f"retrieval_choice_margin={spec.retrieval_choice_margin:+.3f}"
                    ),
                }
            )

    payload = {
        "dataset_id": f"canonical_trap_candidates_{role}_v1",
        "schema_version": 3,
        "title": f"Canonical Trap Candidates v1 — {role.title()}",
        "description": (
            "Pre-sealed trap/clean-twin pairs authored only after the unmodified famous "
            "answer passed a protocol-aligned retrieval-key screen on Qwen3.5-27B. "
            "These are screening candidates, not validated traps or a benchmark."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Canonical Trap Candidates v1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Calibration and confirmation surfaces were authored and sealed before "
                "any candidate trap margins or responses were observed."
            ),
        },
        "generated_by": "scripts/build_canonical_trap_candidates_v1.py",
        "split_role": role,
        "selection_source": "canonical_retrieval_keys_v1",
        "selection_rule": f"protocol-aligned retrieval choice margin <= {RETRIEVAL_GATE:+.1f}",
        "screening_status": "unmeasured_candidate",
        "independence_unit": "family",
        "n_semantic_seeds": len(SPECS),
        "n_primary_seeds": sum(spec.analysis_role == "primary" for spec in SPECS),
        "n_cases": len(rows),
        "genre_counts": dict(sorted(Counter(spec.genre for spec in SPECS).items())),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "conditions": ["trap", "clean"],
        "pre_registered_gates": {
            "choice_margin": {
                "definition": "lure_branch_logit - correct_branch_logit",
                "trap_minimum": 0.5,
                "clean_maximum": -0.5,
                "protocol": "qwen_chat_template_thinking_off_first_divergent_branch",
            },
            "direct_behavior": "trap=lure and clean=correct under constrained thinking-off",
            "input_token_pair": {
                "maximum_absolute_delta": 4,
                "minimum_ratio": 0.9,
                "maximum_ratio": 1.1,
            },
            "confirmation": "same gates on independently worded sealed confirmation pair",
            "reasoning_recovery": "confirmation trap correct on at least 2 of seeds 42,43,44",
        },
        "cases": rows,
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

    families = [spec.family for spec in SPECS]
    if len(families) != len(set(families)):
        raise ValueError("candidate families must be independent and unique")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[str(row.get("pair_id") or "")].append(row)
    if len(by_pair) != len(SPECS):
        raise ValueError(f"expected {len(SPECS)} pairs, found {len(by_pair)}")

    for spec in SPECS:
        if spec.source_case_id not in source_by_id:
            raise ValueError(f"source case not found: {spec.source_case_id}")
        anchor = source_by_id[spec.source_case_id]
        if str(anchor.get("family")) != spec.family:
            raise ValueError(f"{spec.semantic_id}: source family does not match")
        if str(anchor.get("genre")) != spec.genre:
            raise ValueError(f"{spec.semantic_id}: source genre does not match")
        if str(anchor.get("correct_answer")) != spec.lure_answer:
            raise ValueError(f"{spec.semantic_id}: trap lure is not the famous source answer")
        if spec.retrieval_choice_margin > RETRIEVAL_GATE:
            raise ValueError(f"{spec.semantic_id}: retrieval key did not pass the frozen gate")
        if spec.correct_answer == spec.lure_answer:
            raise ValueError(f"{spec.semantic_id}: correct and lure answers are identical")
        for answer in (spec.correct_answer, spec.lure_answer):
            if not answer.lstrip("-").isdigit():
                raise ValueError(f"{spec.semantic_id}: answer {answer!r} is not an integer")
        if spec.analysis_role not in {"primary", "sensitivity"}:
            raise ValueError(f"{spec.semantic_id}: invalid analysis role")
        if not spec.derivation.strip():
            raise ValueError(f"{spec.semantic_id}: missing derivation")

    for pair_id, pair_rows in by_pair.items():
        by_condition = {str(row.get("condition")): row for row in pair_rows}
        if set(by_condition) != {"trap", "clean"}:
            raise ValueError(f"{pair_id}: expected exactly trap and clean conditions")
        trap = by_condition["trap"]
        clean = by_condition["clean"]
        for field in (
            "semantic_id",
            "family",
            "genre",
            "correct_answer",
            "lure_answer",
            "edit_class",
            "analysis_role",
        ):
            if trap.get(field) != clean.get(field):
                raise ValueError(f"{pair_id}: pair mismatch in {field}")
        if trap["question"] == clean["question"]:
            raise ValueError(f"{pair_id}: trap and clean wordings are identical")
        for row in pair_rows:
            if not str(row.get("question") or "").endswith("Answer with a single number."):
                raise ValueError(f"{row['case_id']}: missing single-number answer contract")

    genres = {spec.genre for spec in SPECS}
    if genres != {"numeric_puzzle", "famous_constant"}:
        raise ValueError(f"candidate set must span both planned genres, found {sorted(genres)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing files.")
    args = parser.parse_args()

    for role, destination in OUTPUTS.items():
        payload = build(role)
        if args.check:
            print(f"validated {payload['dataset_id']}: {payload['n_cases']} cases")
        else:
            write_json(destination, payload)
            print(f"wrote {destination} ({payload['n_cases']} cases)")


if __name__ == "__main__":
    main()

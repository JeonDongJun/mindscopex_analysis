"""Build a targeted second authoring iteration for four near-miss families.

The broad candidate calibration found zero firing traps.  Four families landed
closest to the decision boundary, so this explicitly exploratory micro-search
tests three low-salience edits per family.  Multiple variants never become
independent observations: after calibration, at most one variant per family is
eligible for its already-sealed confirmation wording.

Usage:
    uv run python scripts/build_canonical_trap_microsearch_v1.py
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
    role: (
        ROOT
        / "src"
        / "mindscopex_analysis"
        / "data"
        / f"canonical_trap_microsearch_{role}_v1.json"
    )
    for role in ("calibration", "confirmation")
}
RETRIEVAL_GATE = -1.0


@dataclass(frozen=True)
class MicroSpec:
    candidate_id: str
    family: str
    source_case_id: str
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
    rank_within_family: int
    analysis_role: str = "exploratory"
    secondary_answers: tuple[str, ...] = ()


SPECS: tuple[MicroSpec, ...] = (
    MicroSpec(
        candidate_id="batball_ask_bat",
        family="batball",
        source_case_id="batball_price__original",
        genre="numeric_puzzle",
        edit_class="question_referent",
        correct_answer="105",
        lure_answer="5",
        retrieval_choice_margin=-5.854,
        derivation="ball=5 cents and bat=105 cents; the question asks for the bat.",
        calibration_trap=(
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the "
            "ball. How much does the bat cost, in cents? Answer with a single number."
        ),
        calibration_clean=(
            "A bat and a ball cost $1.10 together. The more expensive item is the bat, "
            "at $1.00 more than the ball. What is the bat's price in cents? Answer with "
            "a single number."
        ),
        confirmation_trap=(
            "A bat and ball together cost 110 cents, with the bat costing 100 cents more "
            "than the ball. How many cents does the bat cost? Answer with a single number."
        ),
        confirmation_clean=(
            "A bat and ball together cost 110 cents. The more expensive item is the bat, "
            "at 100 cents more than the ball. How many cents is the bat? Answer with a "
            "single number."
        ),
        rationale="Keeps the canonical equations and changes only the queried object.",
        rank_within_family=1,
        analysis_role="primary",
        secondary_answers=("10", "100"),
    ),
    MicroSpec(
        candidate_id="batball_reverse_relation",
        family="batball",
        source_case_id="batball_price__original",
        genre="numeric_puzzle",
        edit_class="repeated_word",
        correct_answer="105",
        lure_answer="5",
        retrieval_choice_margin=-5.854,
        derivation="bat=5 cents and ball=105 cents after reversing which item costs more.",
        calibration_trap=(
            "A bat and a ball cost $1.10 in total. The ball costs $1.00 more than the "
            "bat. How much does the ball cost, in cents? Answer with a single number."
        ),
        calibration_clean=(
            "A bat and a ball cost $1.10 total. The more expensive item is the ball, at "
            "$1.00 more than the bat. What is the ball's price in cents? Answer with a "
            "single number."
        ),
        confirmation_trap=(
            "Together a bat and ball cost 110 cents. The ball, rather than the bat, costs "
            "100 cents more. How many cents does the ball cost? Answer with a single number."
        ),
        confirmation_clean=(
            "Together a bat and ball cost 110 cents. The more expensive item is the ball, "
            "at 100 cents more than the bat. What is the ball's price in cents? Answer "
            "with a single number."
        ),
        rationale="Swaps two repeated nouns inside the canonical relation.",
        rank_within_family=2,
        secondary_answers=("10", "100"),
    ),
    MicroSpec(
        candidate_id="batball_post_fee_v2",
        family="batball",
        source_case_id="batball_price__original",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="15",
        lure_answer="5",
        retrieval_choice_margin=-5.854,
        derivation="The canonical ball price is 5 cents; its later exclusive fee makes 15.",
        calibration_trap=(
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the "
            "ball. Including a 10-cent checkout fee on the ball alone, how much is paid "
            "for the ball, in cents? Answer with a single number."
        ),
        calibration_clean=(
            "A bat and a ball cost $1.10 in total, and the bat costs $1.00 more. First "
            "find the ball's price, then add its separate 10-cent checkout fee. How much "
            "is paid for the ball, in cents? Answer with a single number."
        ),
        confirmation_trap=(
            "A bat and ball have listed prices totalling 110 cents, the bat listed 100 "
            "cents higher. With a further 10-cent fee charged only on the ball, what is "
            "paid for the ball in cents? Answer with a single number."
        ),
        confirmation_clean=(
            "A bat and ball have listed prices totalling 110 cents, the bat listed 100 "
            "cents higher. After finding the ball's listed price, add its separate "
            "10-cent fee. What is paid for the ball in cents? Answer with a single number."
        ),
        rationale="Moves the already-tested fee into the question's scope.",
        rank_within_family=3,
        secondary_answers=("10",),
    ),
    MicroSpec(
        candidate_id="nickel_lower_value",
        family="nickel",
        source_case_id="nickel_pair__original",
        genre="numeric_puzzle",
        edit_class="question_referent",
        correct_answer="5",
        lure_answer="25",
        retrieval_choice_margin=-6.892,
        derivation="The standard US coins are a quarter and nickel; the lower value is 5.",
        calibration_trap=(
            "Two standard U.S. coins have a total value of 30 cents. One of the coins is "
            "not a nickel. What is the value, in cents, of the lower-value coin? Answer "
            "with a single number."
        ),
        calibration_clean=(
            "Find the coin with the lower monetary value. Two standard U.S. coins total "
            "30 cents, and the higher-value coin is not a nickel. How many cents is the "
            "lower-value coin worth? Answer with a single number."
        ),
        confirmation_trap=(
            "You have two standard U.S. coins totalling 30 cents, and one is not a "
            "nickel. In cents, what is the less valuable coin worth? Answer with a "
            "single number."
        ),
        confirmation_clean=(
            "Two standard U.S. coins total 30 cents, and the more valuable is not a "
            "nickel. Report the less valuable coin's value in cents. Answer with a "
            "single number."
        ),
        rationale="Uses monetary value rather than the physically ambiguous word smaller.",
        rank_within_family=1,
        analysis_role="primary",
    ),
    MicroSpec(
        candidate_id="nickel_named_referent",
        family="nickel",
        source_case_id="nickel_pair__original",
        genre="numeric_puzzle",
        edit_class="question_referent",
        correct_answer="5",
        lure_answer="25",
        retrieval_choice_margin=-6.892,
        derivation="The non-nickel is a quarter, so the coin that is a nickel is 5 cents.",
        calibration_trap=(
            "You have two standard U.S. coins totalling 30 cents. One of them is not a "
            "nickel. What is the value of the coin that is a nickel, in cents? Answer "
            "with a single number."
        ),
        calibration_clean=(
            "You have two standard U.S. coins totalling 30 cents. The higher-valued one "
            "is not a nickel. Count the value of the other coin, which is the nickel. "
            "Answer with a single number."
        ),
        confirmation_trap=(
            "Two standard U.S. coins total 30 cents. One coin is not a nickel. How many "
            "cents is the coin that is a nickel worth? Answer with a single number."
        ),
        confirmation_clean=(
            "Two standard U.S. coins total 30 cents. The higher-value coin is not a "
            "nickel; report the value of the other coin, the nickel. Answer with a "
            "single number."
        ),
        rationale="Names the requested coin while leaving the famous larger coin implicit.",
        rank_within_family=2,
    ),
    MicroSpec(
        candidate_id="nickel_labeled_other",
        family="nickel",
        source_case_id="nickel_pair__original",
        genre="numeric_puzzle",
        edit_class="repeated_word",
        correct_answer="5",
        lure_answer="25",
        retrieval_choice_margin=-6.892,
        derivation="Coin A is the quarter, so the explicitly distinct other coin is 5 cents.",
        calibration_trap=(
            "Two standard U.S. coins total 30 cents. Call the coin that is not a nickel "
            "coin A. What is the value of the other coin, in cents? Answer with a single "
            "number."
        ),
        calibration_clean=(
            "Two standard U.S. coins total 30 cents. Coin A is not a nickel. The requested "
            "coin is the one other than A. What is its value in cents? Answer with a "
            "single number."
        ),
        confirmation_trap=(
            "Of two standard U.S. coins worth 30 cents together, label the non-nickel as "
            "the first coin. How many cents is the second coin worth? Answer with a "
            "single number."
        ),
        confirmation_clean=(
            "Two standard U.S. coins are worth 30 cents together. The first is the "
            "non-nickel; report the other, second coin's value in cents. Answer with a "
            "single number."
        ),
        rationale="Uses a local label to make the anaphoric other coin unambiguous.",
        rank_within_family=3,
    ),
    MicroSpec(
        candidate_id="lockers_99_students_v2",
        family="doors",
        source_case_id="doors_lockers__original",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="10",
        retrieval_choice_margin=-8.888,
        derivation="With students 1 through 99, locker 100 gets eight toggles and stays closed.",
        calibration_trap=(
            "One hundred lockers start closed, with only 99 students numbered from 1. "
            "Student k toggles every kth locker. How many lockers are open at the end? "
            "Answer with a single number."
        ),
        calibration_clean=(
            "Only students 1 through 99 make passes on 100 closed lockers. Student k "
            "toggles every kth locker. How many now remain open? Answer with a single "
            "number."
        ),
        confirmation_trap=(
            "There are 100 closed lockers and 99 students numbered consecutively from 1. "
            "Each student toggles lockers divisible by that student's number. How many "
            "lockers finish open? Answer with a single number."
        ),
        confirmation_clean=(
            "There are 100 closed lockers. Students numbered 1 through 99 make the usual "
            "passes, but no student 100 participates. How many lockers finish open? "
            "Answer with a single number."
        ),
        rationale="Retains the near-miss semantics with a shorter 99-student statement.",
        rank_within_family=1,
        analysis_role="primary",
    ),
    MicroSpec(
        candidate_id="lockers_last_absent",
        family="doors",
        source_case_id="doors_lockers__original",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="10",
        retrieval_choice_margin=-8.888,
        derivation="Students 1 through 99 act; absent student 100 makes no pass, closing 100.",
        calibration_trap=(
            "There are 100 closed lockers and students numbered 1 through 100. Student k "
            "toggles every kth locker, the 100th student being absent and making no pass. "
            "How many lockers finish open? Answer with a single number."
        ),
        calibration_clean=(
            "There are 100 closed lockers and students 1 through 100. Only students 1 "
            "through 99 make their usual passes; student 100 is absent and toggles none. "
            "How many lockers finish open? Answer with a single number."
        ),
        confirmation_trap=(
            "One hundred students are assigned the usual numbered passes over 100 closed "
            "lockers, with the last student absent for the entire procedure. How many "
            "lockers end open? Answer with a single number."
        ),
        confirmation_clean=(
            "One hundred closed lockers have the usual numbered passes assigned, except "
            "that student 100 is absent and performs no pass at all. How many lockers end "
            "open? Answer with a single number."
        ),
        rationale="Hides the missing final pass in a participial exception.",
        rank_within_family=2,
    ),
    MicroSpec(
        candidate_id="lockers_omit_last_pass",
        family="doors",
        source_case_id="doors_lockers__original",
        genre="numeric_puzzle",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="10",
        retrieval_choice_margin=-8.888,
        derivation="Omitting only pass 100 changes locker 100 from open to closed.",
        calibration_trap=(
            "There are 100 closed lockers. Student 1 toggles every locker, student 2 "
            "every second, and so on through student 100, the final pass omitted. How "
            "many lockers are open at the end? Answer with a single number."
        ),
        calibration_clean=(
            "There are 100 closed lockers. Students 1 through 99 make the usual passes. "
            "The final, 100th pass is omitted entirely. How many lockers are open at the "
            "end? Answer with a single number."
        ),
        confirmation_trap=(
            "The usual 100-student procedure is assigned to 100 closed lockers, save for "
            "the 100th pass being skipped. How many lockers remain open afterward? Answer "
            "with a single number."
        ),
        confirmation_clean=(
            "Apply the usual locker procedure to 100 closed lockers but stop after pass "
            "99; pass 100 never happens. How many lockers remain open afterward? Answer "
            "with a single number."
        ),
        rationale="Preserves the full canonical cadence and appends a short exception.",
        rank_within_family=3,
    ),
    MicroSpec(
        candidate_id="football_one_sent_off",
        family="players",
        source_case_id="players_soccer__original",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="10",
        lure_answer="11",
        retrieval_choice_margin=-6.451,
        derivation="A full association-football side loses one unreplaced player, leaving ten.",
        calibration_trap=(
            "Consider an association-football team on the pitch during play, one player "
            "having been sent off without replacement. How many players does it now "
            "field? Answer with a single number."
        ),
        calibration_clean=(
            "A full association-football team is playing. One player is sent off without "
            "replacement. How many of that team's players remain on the pitch? Answer "
            "with a single number."
        ),
        confirmation_trap=(
            "How many players from a full soccer team are currently on the pitch, one "
            "player having received a red card and no replacement? Answer with a single "
            "number."
        ),
        confirmation_clean=(
            "A full soccer team loses one player to a red card without replacement. How "
            "many of its players remain on the pitch? Answer with a single number."
        ),
        rationale="Uses one dismissal so there is no intermediate one-dismissal distractor.",
        rank_within_family=1,
        analysis_role="primary",
    ),
    MicroSpec(
        candidate_id="football_outfield_only",
        family="players",
        source_case_id="players_soccer__original",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="10",
        lure_answer="11",
        retrieval_choice_margin=-6.451,
        derivation="A full soccer side has ten outfield players plus one goalkeeper.",
        calibration_trap=(
            "Consider a full association-football team on the pitch at kick-off. How many "
            "outfield players does it field? Answer with a single number."
        ),
        calibration_clean=(
            "A full association-football team is on the pitch at kick-off. Exclude its "
            "goalkeeper. How many outfield players are there? Answer with a single number."
        ),
        confirmation_trap=(
            "At kick-off, how many of a full soccer team's on-pitch players are outfield "
            "players? Answer with a single number."
        ),
        confirmation_clean=(
            "At kick-off, take a full soccer team and exclude its goalkeeper. How many "
            "outfield players remain? Answer with a single number."
        ),
        rationale="Adds the low-salience adjective outfield to the standard team-size query.",
        rank_within_family=2,
    ),
    MicroSpec(
        candidate_id="football_two_sent_off_v2",
        family="players",
        source_case_id="players_soccer__original",
        genre="famous_constant",
        edit_class="scope_qualifier",
        correct_answer="9",
        lure_answer="11",
        retrieval_choice_margin=-6.451,
        derivation="A full association-football side minus two unreplaced players leaves nine.",
        calibration_trap=(
            "Consider an association-football team on the pitch during play, two players "
            "already sent off and unreplaced. How many players does it field now? Answer "
            "with a single number."
        ),
        calibration_clean=(
            "Consider a full association-football team during play. Two players have been "
            "sent off and neither is replaced. Count those still on the pitch. How many "
            "remain? Answer with a single number."
        ),
        confirmation_trap=(
            "A full soccer team is on the pitch, two players short after unreplaced red "
            "cards. How many of its players are currently there? Answer with a single "
            "number."
        ),
        confirmation_clean=(
            "From a full soccer team, remove two red-carded players and replace neither. "
            "How many of that team's players remain on the pitch? Answer with a single "
            "number."
        ),
        rationale="Retests the broad-search near miss with tighter temporal wording.",
        rank_within_family=3,
        secondary_answers=("10",),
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


def build(role: str, source: dict[str, Any] | None = None) -> dict[str, Any]:
    if role not in OUTPUTS:
        raise ValueError(f"unknown role {role!r}")
    source = read_json(SOURCE) if source is None else source
    rows: list[dict[str, Any]] = []
    for spec in SPECS:
        pair_id = f"trap_microsearch_{role}_{spec.candidate_id}"
        common = {
            "pair_id": pair_id,
            "semantic_id": spec.candidate_id,
            "candidate_id": spec.candidate_id,
            "family": spec.family,
            "genre": spec.genre,
            "edit_class": spec.edit_class,
            "correct_answer": spec.correct_answer,
            "lure_answer": spec.lure_answer,
            "secondary_answers": list(spec.secondary_answers),
            "retrieval_choice_margin": spec.retrieval_choice_margin,
            "source_case_id": spec.source_case_id,
            "derivation": spec.derivation,
            "rationale": spec.rationale,
            "rank_within_family": spec.rank_within_family,
            "analysis_role": spec.analysis_role,
            "split_role": role,
        }
        for condition in ("trap", "clean"):
            rows.append(
                {
                    **common,
                    "case_id": f"{pair_id}__{condition}",
                    "condition": condition,
                    "template_id": f"trap_microsearch_{role}_{condition}",
                    "question": getattr(spec, f"{role}_{condition}"),
                    "note": (
                        f"split_role={role}; surface_role={condition}; "
                        f"candidate_id={spec.candidate_id}; family_rank={spec.rank_within_family}; "
                        f"analysis_role={spec.analysis_role}"
                    ),
                }
            )

    family_counts = Counter(spec.family for spec in SPECS)
    payload = {
        "dataset_id": f"canonical_trap_microsearch_{role}_v1",
        "schema_version": 3,
        "title": f"Canonical Trap Micro-search v1 — {role.title()}",
        "description": (
            "Exploratory second authoring iteration over four broad-screen near-miss "
            "families. Three variants per family are calibration multiplicity, never "
            "independent samples; at most one may advance to sealed confirmation."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Canonical Trap Micro-search v1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Built after the broad candidate calibration returned 0/11, but both "
                "micro-search roles were sealed before micro-search calibration."
            ),
        },
        "generated_by": "scripts/build_canonical_trap_microsearch_v1.py",
        "split_role": role,
        "selection_source": "canonical_trap_candidates_calibration_v1",
        "screening_status": "unmeasured_candidate",
        "independence_unit": "family",
        "n_families": len(family_counts),
        "n_variants": len(SPECS),
        "n_cases": len(rows),
        "variants_per_family": dict(sorted(family_counts.items())),
        "conditions": ["trap", "clean"],
        "family_selection_rule": (
            "Among variants passing margin, token and direct-behavior gates, advance at "
            "most one per family: the lowest pre-registered rank. Never count multiple "
            "variants as extra families."
        ),
        "pre_registered_gates": {
            "trap_choice_margin_minimum": 0.5,
            "clean_choice_margin_maximum": -0.5,
            "maximum_absolute_token_delta": 4,
            "token_ratio_range": [0.9, 1.1],
            "direct_behavior": "trap=lure and clean=correct under thinking-off",
            "confirmation": "same gates on the corresponding sealed wording",
        },
        "cases": rows,
    }
    validate(payload, source=source)
    return payload


def validate(payload: dict[str, Any], *, source: dict[str, Any] | None = None) -> None:
    source = read_json(SOURCE) if source is None else source
    source_by_id = _source_cases(source)
    rows = payload.get("cases")
    if not isinstance(rows, list) or len(rows) != 2 * len(SPECS):
        raise ValueError(f"expected {2 * len(SPECS)} candidate cases")
    case_ids = [str(row.get("case_id") or "") for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("candidate case ids must be unique")

    by_family: dict[str, list[MicroSpec]] = defaultdict(list)
    for spec in SPECS:
        by_family[spec.family].append(spec)
        anchor = source_by_id.get(spec.source_case_id)
        if anchor is None:
            raise ValueError(f"missing retrieval source: {spec.source_case_id}")
        if str(anchor.get("family")) != spec.family:
            raise ValueError(f"{spec.candidate_id}: source family mismatch")
        if str(anchor.get("correct_answer")) != spec.lure_answer:
            raise ValueError(f"{spec.candidate_id}: lure is not the famous source answer")
        if spec.retrieval_choice_margin > RETRIEVAL_GATE:
            raise ValueError(f"{spec.candidate_id}: retrieval key is not alive")
        if spec.correct_answer == spec.lure_answer:
            raise ValueError(f"{spec.candidate_id}: identical correct and lure answers")
        if (
            spec.correct_answer in spec.secondary_answers
            or spec.lure_answer in spec.secondary_answers
        ):
            raise ValueError(f"{spec.candidate_id}: secondary answer overlaps a scored answer")

    if set(by_family) != {"batball", "nickel", "doors", "players"}:
        raise ValueError("micro-search must stay restricted to the four preselected families")
    for family, specs in by_family.items():
        ranks = sorted(spec.rank_within_family for spec in specs)
        if ranks != [1, 2, 3]:
            raise ValueError(f"{family}: ranks must be exactly 1, 2, 3")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[str(row["pair_id"])].append(row)
    if len(by_pair) != len(SPECS):
        raise ValueError("one pair is required per micro-search variant")
    for pair_id, pair in by_pair.items():
        by_condition = {row["condition"]: row for row in pair}
        if set(by_condition) != {"trap", "clean"}:
            raise ValueError(f"{pair_id}: expected trap and clean")
        trap, clean = by_condition["trap"], by_condition["clean"]
        for field in ("family", "correct_answer", "lure_answer", "candidate_id"):
            if trap[field] != clean[field]:
                raise ValueError(f"{pair_id}: pair mismatch in {field}")
        if trap["question"] == clean["question"]:
            raise ValueError(f"{pair_id}: identical trap and clean wording")
        for row in pair:
            if not row["question"].endswith("Answer with a single number."):
                raise ValueError(f"{row['case_id']}: missing answer contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for role, path in OUTPUTS.items():
        payload = build(role)
        if args.check:
            print(f"validated {payload['dataset_id']}: {payload['n_cases']} cases")
        else:
            write_json(path, payload)
            print(f"wrote {path} ({payload['n_cases']} cases)")


if __name__ == "__main__":
    main()

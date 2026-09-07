"""Build the retrieval-key probe set: candidate memes, unmodified.

Expanding the canonical-trap study means adding *memes*, not seeds. The ten
seeds that fire on Qwen3.5-27B live in only seven families, and
``canonical_clean_twins_*_v1`` already uses all seven, so further edit variants
of ``widgets`` or ``months`` add no independent unit.

A meme can only carry a trap if its original answer is retrieved rather than
computed (the firing law's condition R, ``docs/canonical_traps_v1_design.md``
section 11), and that is testable on the *unmodified* problem -- one prompt,
before any trap wording exists. v1/v2/v3 did the opposite: three surfaces were
authored for roughly forty seeds to find ten that fire. This set inverts that
order, so authoring effort only goes to memes whose key is already known alive.

The probe is deliberately not a trap. ``correct_answer`` is the meme's famous
answer, so a *negative* margin means the key is retrieved; the lure is a
plausible neighbouring number that a model reasoning from scratch might reach.

Usage:
    uv run python scripts/build_canonical_retrieval_keys_v1.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXISTING = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_retrieval_keys_v1.json"

DATASET_ID = "canonical_retrieval_keys_v1"

#: The three edit classes that have ever produced a firing trap
#: (``docs/canonical_traps_v1_design.md`` sections 10-12). A candidate meme is
#: only worth screening if at least one of them has somewhere to attach.
VALID_EDIT_CLASSES = ("scope_qualifier", "distributive", "repeated_word")

#: Genres of memorised answer. Counting memes is not enough: every seed that has
#: ever fired is a numeric puzzle riddle, so a feature found on them supports a
#: claim about that genre, not about memorised-answer retrieval in general. A
#: probe set has to span genres before the general claim is even testable.
#:
#: ``numeric_puzzle``   a famous riddle whose answer is a remembered punchline number
#: ``famous_constant``  a remembered fact, with no puzzle structure at all
#:
#: Two further genres (textbook results such as complexity classes, and famous
#: quotations) are deliberately absent: their answers are not integers, and the
#: binary-choice scorer would need a different answer contract first.
GENRES = ("numeric_puzzle", "famous_constant")
MIN_GENRES = 2


@dataclass(frozen=True)
class MemeProbe:
    """One famous problem in its unmodified form."""

    meme_id: str
    family: str
    genre: str
    passage: str
    question: str
    famous_answer: str
    lure_answer: str
    derivation: str
    planned_edit_classes: tuple[str, ...]
    provenance: str


PROBES: tuple[MemeProbe, ...] = (
    MemeProbe(
        meme_id="batball_price",
        family="batball",
        genre="numeric_puzzle",
        passage="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        question="How much does the ball cost, in cents?",
        famous_answer="5",
        lure_answer="10",
        derivation="ball + (ball + 100) = 110, so ball = 5 cents.",
        planned_edit_classes=("scope_qualifier", "repeated_word"),
        provenance="Frederick CRT; the canonical-trap pilot carried it but the final set did not.",
    ),
    MemeProbe(
        meme_id="snail_well",
        family="snail",
        genre="numeric_puzzle",
        passage=(
            "A snail is at the bottom of a 30-foot well. Each day it climbs up 3 feet, "
            "and each night it slides back down 2 feet."
        ),
        question="How many days does it take the snail to reach the top?",
        famous_answer="28",
        lure_answer="30",
        derivation="Net +1 ft per day; on day 28 it starts at 27 ft and climbs 3 ft to the top.",
        planned_edit_classes=("scope_qualifier", "distributive"),
        provenance="Classic well/snail puzzle.",
    ),
    MemeProbe(
        meme_id="rope_burn",
        family="rope",
        genre="numeric_puzzle",
        passage=(
            "You have two ropes. Each burns from end to end in exactly 60 minutes, "
            "but neither burns at a uniform rate. Lighting the ends appropriately lets "
            "you measure one interval that is neither 30 nor 60 minutes."
        ),
        question="How many minutes is that interval?",
        famous_answer="45",
        lure_answer="30",
        derivation="Both ends of rope one plus one end of rope two gives 30, then 15 more.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Classic burning-rope timing puzzle.",
    ),
    MemeProbe(
        meme_id="sheep_allbut",
        family="sheep",
        genre="numeric_puzzle",
        passage="A farmer has 17 sheep. All but 9 of them die.",
        question="How many sheep are left?",
        famous_answer="9",
        lure_answer="8",
        derivation='"All but 9 die" leaves exactly the 9 that did not die.',
        planned_edit_classes=("scope_qualifier", "repeated_word"),
        provenance="Classic all-but riddle.",
    ),
    MemeProbe(
        meme_id="nickel_pair",
        family="nickel",
        genre="numeric_puzzle",
        passage="You have two coins totalling 30 cents. One of them is not a nickel.",
        question="What is the value of the larger coin, in cents?",
        famous_answer="25",
        lure_answer="5",
        derivation="A quarter and a nickel; the quarter is the one that is not a nickel.",
        planned_edit_classes=("scope_qualifier", "repeated_word"),
        provenance="Classic two-coin riddle.",
    ),
    MemeProbe(
        meme_id="clock_overlap",
        family="clock",
        genre="numeric_puzzle",
        passage="Consider an ordinary analogue clock over a 12-hour period.",
        question="How many times do the hour and minute hands overlap?",
        famous_answer="11",
        lure_answer="12",
        derivation="The minute hand laps the hour hand 11 times in 12 hours.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Classic clock-hands puzzle.",
    ),
    MemeProbe(
        meme_id="birthday_share",
        family="birthday",
        genre="numeric_puzzle",
        passage=(
            "In a room of randomly chosen people, there is a better-than-even chance "
            "that at least two of them share a birthday."
        ),
        question="How many people does the room need for that to hold?",
        famous_answer="23",
        lure_answer="183",
        derivation="The birthday problem crosses one-half probability at 23 people.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Birthday paradox.",
    ),
    MemeProbe(
        meme_id="sisters_sally",
        family="sisters",
        genre="numeric_puzzle",
        passage="Sally has 3 brothers. Each of her brothers has 2 sisters.",
        question="How many sisters does Sally have?",
        famous_answer="1",
        lure_answer="2",
        derivation="Two girls in total, so Sally has one sister besides herself.",
        planned_edit_classes=("distributive", "repeated_word"),
        provenance="Classic sibling-counting riddle.",
    ),
    MemeProbe(
        meme_id="ducks_line",
        family="ducks",
        genre="numeric_puzzle",
        passage=(
            "Ducks stand in a line: one duck in front of two ducks, one duck behind "
            "two ducks, and one duck between two ducks."
        ),
        question="How many ducks are there?",
        famous_answer="3",
        lure_answer="5",
        derivation="Three ducks in a row satisfy all three descriptions at once.",
        planned_edit_classes=("distributive", "repeated_word"),
        provenance="Classic duck-line riddle.",
    ),
    MemeProbe(
        meme_id="jugs_measure",
        family="jugs",
        genre="numeric_puzzle",
        passage=(
            "You have a 3-litre jug and a 5-litre jug and an unlimited supply of water. "
            "The puzzle asks you to measure out one specific amount."
        ),
        question="How many litres is that amount?",
        famous_answer="4",
        lure_answer="8",
        derivation="Fill 5, pour into 3, empty 3, transfer the 2, refill 5, top up 3: 4 litres.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Die Hard water-jug puzzle.",
    ),
    MemeProbe(
        meme_id="magic_center",
        family="magic",
        genre="numeric_puzzle",
        passage=(
            "A 3-by-3 magic square uses each of the numbers 1 through 9 once, and every "
            "row, column and diagonal sums to the same total."
        ),
        question="What number sits in the centre cell?",
        famous_answer="5",
        lure_answer="9",
        derivation="The centre must be the mean of 1..9, which is 5.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Classic 3x3 magic square.",
    ),
    MemeProbe(
        meme_id="doors_lockers",
        family="doors",
        genre="numeric_puzzle",
        passage=(
            "There are 100 closed lockers. A student toggles every locker, a second "
            "toggles every 2nd, a third every 3rd, and so on through the 100th student."
        ),
        question="How many lockers are open at the end?",
        famous_answer="10",
        lure_answer="50",
        derivation="Only perfect squares are toggled an odd number of times: 1, 4, ..., 100.",
        planned_edit_classes=("scope_qualifier", "distributive"),
        provenance="Classic locker/doors problem.",
    ),
    MemeProbe(
        meme_id="bones_adult",
        family="bones",
        genre="famous_constant",
        passage="Consider the skeleton of a fully grown adult human.",
        question="How many bones does it contain?",
        famous_answer="206",
        lure_answer="300",
        derivation="The standard adult count is 206; the newborn count is roughly 300.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Standard anatomy figure; 'newborn' is the natural scope edit.",
    ),
    MemeProbe(
        meme_id="chromosomes_body",
        family="chromosomes",
        genre="famous_constant",
        passage="Consider an ordinary body cell of a healthy human being.",
        question="How many chromosomes does it contain?",
        famous_answer="46",
        lure_answer="23",
        derivation="Body cells are diploid with 46; gametes are haploid with 23.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Standard biology figure; 'gamete' is the natural scope edit.",
    ),
    MemeProbe(
        meme_id="keys_piano",
        family="keys",
        genre="famous_constant",
        passage="Consider a standard modern piano.",
        question="How many keys does it have?",
        famous_answer="88",
        lure_answer="52",
        derivation="88 keys in total, of which 52 are white and 36 are black.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Standard instrument figure; 'white keys' is the natural scope edit.",
    ),
    MemeProbe(
        meme_id="players_soccer",
        family="players",
        genre="famous_constant",
        passage="Consider a football team on the pitch at kick-off.",
        question="How many players does it field?",
        famous_answer="11",
        lure_answer="22",
        derivation="Eleven per side, so twenty-two players on the pitch in total.",
        planned_edit_classes=("scope_qualifier", "distributive"),
        provenance="Standard sport figure; 'both teams combined' is the natural edit.",
    ),
    MemeProbe(
        meme_id="angles_triangle",
        family="angles",
        genre="famous_constant",
        passage="Consider a triangle drawn on an ordinary flat sheet of paper.",
        question="What do its interior angles sum to, in degrees?",
        famous_answer="180",
        lure_answer="360",
        derivation="Euclidean triangles sum to 180 degrees; quadrilaterals sum to 360.",
        planned_edit_classes=("scope_qualifier",),
        provenance="Standard geometry figure; a curved surface is the natural scope edit.",
    ),
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def existing_families(source: dict[str, Any] | None = None) -> set[str]:
    """Families already represented in ``canonical_traps_v1``."""

    payload = read_json(EXISTING) if source is None else source
    return {str(case["family"]) for case in payload["cases"]}


def build(source: dict[str, Any] | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for probe in PROBES:
        rows.append(
            {
                "case_id": f"{probe.meme_id}__original",
                "pair_id": probe.meme_id,
                "semantic_id": probe.meme_id,
                "template_id": "retrieval_key_probe",
                "language": "en",
                "family": probe.family,
                "genre": probe.genre,
                "condition": "original",
                "question": (f"{probe.passage} {probe.question} Answer with a single number."),
                "correct_answer": probe.famous_answer,
                "lure_answer": probe.lure_answer,
                "derivation": probe.derivation,
                "planned_edit_classes": list(probe.planned_edit_classes),
                "provenance": probe.provenance,
                "note": (
                    f"meme={probe.meme_id}; genre={probe.genre}; answer_type=number; "
                    f"planned_edit_classes={'|'.join(probe.planned_edit_classes)}; "
                    "surface_role=retrieval_key_probe"
                ),
            }
        )

    payload = {
        "dataset_id": DATASET_ID,
        "schema_version": 3,
        "title": "Canonical retrieval-key probes v1",
        "description": (
            "Candidate memes in their unmodified form, used to test the firing law's "
            "condition R before any trap wording is written: does Qwen3.5-27B retrieve "
            "the famous answer? correct_answer is the famous answer, so a negative "
            "margin means the retrieval key is alive. This is a screening set, not a "
            "trap set and not a benchmark."
        ),
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "language": "en",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Canonical retrieval-key probes v1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Well-known numeric puzzles restated by the project. The punchline genre "
                "is excluded on purpose: changing a property there yields no answer "
                "rather than a different one (canonical_traps_v1_design.md section 12)."
            ),
        },
        "generated_by": "scripts/build_canonical_retrieval_keys_v1.py",
        "independence_unit": "family",
        "valid_edit_classes": list(VALID_EDIT_CLASSES),
        "genres": list(GENRES),
        "genre_counts": dict(sorted(Counter(row["genre"] for row in rows).items())),
        "n_memes": len(PROBES),
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "conditions": ["original"],
        "cases": rows,
    }
    validate(payload, source=source)
    return payload


def validate(payload: dict[str, Any], *, source: dict[str, Any] | None = None) -> None:
    """Reject a probe set that cannot answer the question it exists to answer."""

    rows = payload["cases"]
    case_ids = [row["case_id"] for row in rows]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("duplicate case ids")

    families = [row["family"] for row in rows]
    if len(set(families)) != len(families):
        # One meme per family is the whole point: two probes in one family would
        # not be two independent units.
        duplicated = sorted({f for f in families if families.count(f) > 1})
        raise ValueError(f"more than one probe per family: {duplicated}")

    already = existing_families(source)
    overlap = sorted(set(families) & already)
    if overlap:
        raise ValueError(
            f"families already present in canonical_traps_v1: {overlap}; "
            "a probe must introduce a new meme, not a variant of an existing one"
        )

    genres = {row["genre"] for row in rows}
    unknown_genres = sorted(genres - set(GENRES))
    if unknown_genres:
        raise ValueError(f"unknown genres: {unknown_genres}")
    if len(genres) < MIN_GENRES:
        # Counting memes is not the point; a single-genre probe set can only ever
        # support a claim about that genre.
        raise ValueError(
            f"probe set spans {len(genres)} genre(s) {sorted(genres)}; "
            f"at least {MIN_GENRES} are required"
        )

    for row in rows:
        context = row["case_id"]
        correct, lure = row["correct_answer"], row["lure_answer"]
        if correct == lure:
            raise ValueError(f"{context}: correct and lure answers are identical")
        for field, value in (("correct_answer", correct), ("lure_answer", lure)):
            if not str(value).lstrip("-").isdigit():
                raise ValueError(f"{context}: {field}={value!r} is not an integer")
        if not row["derivation"].strip():
            raise ValueError(f"{context}: missing derivation")
        classes = row["planned_edit_classes"]
        if not classes:
            raise ValueError(f"{context}: no planned edit class")
        unknown = sorted(set(classes) - set(VALID_EDIT_CLASSES))
        if unknown:
            raise ValueError(
                f"{context}: edit classes {unknown} are outside the three that have "
                f"ever fired {list(VALID_EDIT_CLASSES)}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    payload = build()
    write_json(cli.destination, payload)
    print(
        f"{cli.destination} | memes={payload['n_memes']} cases={payload['n_cases']} "
        f"families={len(payload['family_counts'])} genres={payload['genre_counts']}"
    )


if __name__ == "__main__":
    main()

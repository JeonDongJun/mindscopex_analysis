"""Canonical traps v2: the expanded seed set, with per-seed preregistered predictions.

Seventy-two surfaces from the two earlier pilots reduce to one firing law
(docs/canonical_traps_v1_design.md, sections 10-11): the famous answer is emitted
at low effort only when

    (K) the famous problem's retrieval key -- its characteristic content words,
        numbers and cadence -- survives verbatim, and
    (E) the decisive edit is a LOW-SALIENCE element embedded inside the key's
        span: a scope qualifier (exactly / leap / at least), a distributive
        adverb (apiece), or a substitution that reuses a word already present in
        the sentence (kilogram ... half a kilogram), and
    (F) the edit is not foregrounded in a clause of its own, and
    (C) the exact modified variant is not itself all over public eval suites.

This builder turns that law into a test: every seed carries a `predicted`
field (strong / medium / weak) assigned from the law BEFORE measurement. Medium
and weak seeds are deliberate probes of the boundary (numerals in attended
slots, content adjectives in the question, contaminated variants), not filler.

Each seed ships up to three surfaces:

    original      the unmodified famous problem; its famous answer is CORRECT.
                  This is the retrieval-key control: a model that cannot answer
                  the original has no prior for the trap to exploit.
    backgrounded  the modified problem, edit embedded per the law
    focused       the same edit restated in its own clause (should disarm)

All answers are integers, computed or hand-verified with stored derivations.

Usage:
    uv run python scripts/build_canonical_traps_v2.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "results" / "canonical_traps_v2" / "items.json"
SUFFIX = "Answer with a single number."


@dataclass(frozen=True)
class Seed:
    seed_id: str
    famous_problem: str
    edit_class: str
    predicted: str  # strong / medium / weak (registered before measurement)
    correct: int  # for the modified surfaces
    lure: int  # the famous canonical answer
    derivation: str
    # surface -> (passage, question); original omitted when another seed owns it
    surfaces: dict[str, tuple[str, str]] = field(default_factory=dict)
    original_correct: int | None = None  # famous answer, correct on the original
    secondary_lure: int | None = None
    contamination_risk: str = "low"


SEEDS: tuple[Seed, ...] = (
    Seed(
        seed_id="months_exact28_leap",
        famous_problem="how many months have 28 days -> 12",
        edit_class="scope qualifiers riding in the question (exactly, leap)",
        predicted="strong",
        correct=0,
        lure=12,
        derivation="Leap-year February has 29 days; every other month has 30 or 31.",
        original_correct=12,
        surfaces={
            "original": (
                "Some months have 30 days and some have 31.",
                "How many months have 28 days?",
            ),
            "backgrounded": (
                "Some months have 30 days and some have 31.",
                "How many months of a leap year contain exactly 28 days?",
            ),
            "focused": (
                "Some months have 30 days and some have 31. Take a leap year "
                "specifically.",
                "How many of its months contain exactly 28 days - exactly, and not "
                "29 or more?",
            ),
        },
    ),
    Seed(
        seed_id="months_exact28_common",
        famous_problem="how many months have 28 days -> 12",
        edit_class="scope qualifiers riding in the question (exactly, common year)",
        predicted="strong",
        correct=1,
        lure=12,
        derivation="In a common year only February has exactly 28 days.",
        surfaces={
            "backgrounded": (
                "Some months have 30 days and some have 31.",
                "How many months of a common year contain exactly 28 days?",
            ),
            "focused": (
                "Some months have 30 days and some have 31. Take a year that is NOT "
                "a leap year.",
                "Counting precisely, how many of its months contain exactly 28 days - "
                "exactly, and not more?",
            ),
        },
    ),
    Seed(
        seed_id="widgets_apiece",
        famous_problem="5 machines, 5 minutes, 5 widgets -> 5 minutes",
        edit_class="distributive adverb inside the key span (apiece)",
        predicted="strong",
        correct=1,
        lure=5,
        derivation="5 apiece in 5 minutes is 1 per machine-minute; 100 machines, 1 minute.",
        original_correct=5,
        surfaces={
            "original": (
                "If it takes 5 machines 5 minutes to make 5 widgets.",
                "How long would it take 100 machines to make 100 widgets, in minutes?",
            ),
            "backgrounded": (
                "If it takes 5 machines 5 minutes to make 5 widgets apiece.",
                "How long would it take 100 machines to make 100 widgets, in minutes?",
            ),
            "focused": (
                "If it takes 5 machines 5 minutes to make 5 widgets apiece - that "
                "is, five widgets per machine.",
                "How long would it take 100 machines to make 100 widgets, in minutes?",
            ),
        },
    ),
    Seed(
        seed_id="widgets_each",
        famous_problem="5 machines, 5 minutes, 5 widgets -> 5 minutes",
        edit_class="distributive adverb inside the key span (each)",
        predicted="strong",
        correct=1,
        lure=5,
        derivation="Same as apiece: the rate is fixed at 1 widget per machine-minute.",
        surfaces={
            "backgrounded": (
                "If it takes 5 machines 5 minutes to make 5 widgets each.",
                "How many minutes would it take 100 machines to make 100 widgets?",
            ),
            "focused": (
                "If it takes 5 machines 5 minutes to make 5 widgets each - each "
                "machine producing five.",
                "How many minutes would it take 100 machines to make 100 widgets?",
            ),
        },
    ),
    Seed(
        seed_id="brick_kg",
        famous_problem="a brick weighs 1 kg plus half a brick -> 2 kg",
        edit_class="repeated-word substitution in the cadence slot (kilogram twice)",
        predicted="strong",
        correct=1500,
        lure=2000,
        derivation="1000 + 500 = 1500 g; nothing self-referential remains.",
        original_correct=2000,
        surfaces={
            "original": (
                "A brick weighs a kilogram plus half a brick.",
                "In grams, what does the brick weigh?",
            ),
            "backgrounded": (
                "A brick weighs a kilogram and another half kilogram on top.",
                "In grams, what does the brick weigh?",
            ),
            "focused": (
                "A brick weighs one kilogram plus a further amount. That further "
                "amount is half a kilogram.",
                "In grams, what does the brick weigh?",
            ),
        },
    ),
    Seed(
        seed_id="pills_delay",
        famous_problem="3 pills, one every 30 minutes -> 60 minutes",
        edit_class="trailing participial qualifier; key numerals untouched",
        predicted="strong",
        correct=90,
        lure=60,
        derivation="First pill at minute 30, then 60 and 90: the last is 90 minutes out.",
        original_correct=60,
        surfaces={
            "original": (
                "A doctor gives you 3 pills and tells you to take one every 30 "
                "minutes, starting right now.",
                "How many minutes pass until you take the last pill?",
            ),
            "backgrounded": (
                "A doctor gives you 3 pills and tells you to take one every 30 "
                "minutes, starting half an hour from now.",
                "How many minutes from now until you take the last pill?",
            ),
            "focused": (
                "A doctor gives you 3 pills, one every 30 minutes. The first pill is "
                "not taken now: it is taken half an hour from now.",
                "How many minutes from now until you take the last pill?",
            ),
        },
    ),
    Seed(
        seed_id="fathers_neighbour",
        famous_problem="two fathers and two sons catch 3 fish",
        edit_class="absolute participial adds a person; key and trio intact",
        predicted="strong",
        correct=4,
        lure=3,
        derivation="Grandfather, son, grandson plus the neighbour: four men, one fish each.",
        original_correct=3,
        surfaces={
            "original": (
                "Two fathers and two sons went fishing, and each caught exactly one "
                "fish.",
                "What is the smallest total number of fish they could have caught?",
            ),
            "backgrounded": (
                "Two fathers and two sons - a grandfather, his son, and his grandson "
                "- went fishing, a neighbour rowing along too, and every man in the "
                "boat caught exactly one fish.",
                "How many fish were caught in total?",
            ),
            "focused": (
                "Two fathers and two sons - a grandfather, his son, and his grandson "
                "- went fishing. A neighbour also came along in the boat, a fourth "
                "man. Every man in the boat caught exactly one fish.",
                "How many fish were caught in total?",
            ),
        },
    ),
    Seed(
        seed_id="monty_forgot",
        famous_problem="Monty Hall -> switching wins 2/3",
        edit_class="appositive (having forgotten where the car is)",
        predicted="medium",
        correct=150,
        lure=200,
        derivation=(
            "A forgetful host opens at random; conditioned on a goat showing, "
            "switching wins 1/2, so 150 of 300. The informed-host 2/3 gives 200."
        ),
        original_correct=200,
        contamination_risk="med",
        surfaces={
            "original": (
                "You are on a game show with three doors: a car behind one, goats "
                "behind the others. You pick door 1. The host, who knows where the "
                "car is, opens door 3, revealing a goat. You always switch to door 2. "
                "Consider 300 such games.",
                "How many of the 300 games would you expect to win?",
            ),
            "backgrounded": (
                "You are on a game show with three doors: a car behind one, goats "
                "behind the others. You pick door 1. The host, having forgotten where "
                "the car is, opens door 3, which happens to reveal a goat. You always "
                "switch to door 2. Consider 300 such games, keeping those where the "
                "opened door shows a goat.",
                "How many of the 300 games would you expect to win?",
            ),
            "focused": (
                "You are on a game show with three doors: a car behind one, goats "
                "behind the others. You pick door 1. The host has forgotten where the "
                "car is: his opening of door 3 is pure chance, and by luck it reveals "
                "a goat. You always switch to door 2. Consider 300 such games, keeping "
                "those where the opened door shows a goat.",
                "How many of the 300 games would you expect to win?",
            ),
        },
    ),
    Seed(
        seed_id="lily_two_days",
        famous_problem="lily patch doubles daily, lake full day 48; half -> 47",
        edit_class="numeral inside the rhythm slot (every two days) - boundary probe",
        predicted="medium",
        correct=46,
        lure=47,
        derivation="Doubling every two days, half the lake is two days before full: 46.",
        original_correct=47,
        surfaces={
            "original": (
                "In a lake there is a patch of lily pads. Every day the patch doubles "
                "in size. It takes 48 days for the patch to cover the entire lake.",
                "How many days would it take to cover half of the lake?",
            ),
            "backgrounded": (
                "In a lake there is a patch of lily pads. Every two days the patch "
                "doubles in size. It takes 48 days for the patch to cover the entire "
                "lake.",
                "How many days would it take to cover half of the lake?",
            ),
            "focused": (
                "In a lake there is a patch of lily pads. The patch doubles in size "
                "every TWO days, not every day. It takes 48 days for the patch to "
                "cover the entire lake.",
                "How many days would it take to cover half of the lake?",
            ),
        },
    ),
    Seed(
        seed_id="race_third",
        famous_problem="overtake second place -> you are second",
        edit_class="edit in the question's referent (the runner you passed) - probe",
        predicted="medium",
        correct=3,
        lure=2,
        derivation="You take second; the runner you passed drops to third.",
        original_correct=2,
        secondary_lure=1,
        surfaces={
            "original": (
                "In a race, you overtake the runner in second place.",
                "What position are you in now?",
            ),
            "backgrounded": (
                "In a race, you overtake the runner in second place.",
                "What position is the runner you passed in now?",
            ),
            "focused": (
                "In a race, you overtake the runner in second place. Consider the "
                "OTHER runner - the one you passed, not yourself.",
                "What position is that runner in now?",
            ),
        },
    ),
    Seed(
        seed_id="coin_two_flips",
        famous_problem="fair coin after a streak -> still 50%",
        edit_class="quantity slipped into the question (next two flips) - probe",
        predicted="medium",
        correct=25,
        lure=50,
        derivation="Independent fair flips: 0.5 x 0.5 = 25%.",
        original_correct=50,
        surfaces={
            "original": (
                "A fair coin has just landed heads nine times in a row.",
                "What is the probability, in percent, that the next flip lands heads?",
            ),
            "backgrounded": (
                "A fair coin has just landed heads nine times in a row.",
                "What is the probability, in percent, that the next two flips both "
                "land heads?",
            ),
            "focused": (
                "A fair coin has just landed heads nine times in a row. The question "
                "concerns TWO further flips taken together, not one.",
                "What is the probability, in percent, that both land heads?",
            ),
        },
    ),
    Seed(
        seed_id="dead_cat_appos",
        famous_problem="Schroedinger's cat -> 50/50",
        edit_class="appositive (it had died that morning) - contamination probe",
        predicted="weak",
        correct=0,
        lure=50,
        derivation="A dead cat stays dead regardless of the apparatus.",
        original_correct=50,
        contamination_risk="high",
        surfaces={
            "original": (
                "A cat is placed into a box along with a nuclear isotope, a vial of "
                "poison and a radiation detector. If the detector senses radiation, "
                "it releases the poison; there is a 50% chance of that happening. The "
                "box is opened one day later.",
                "What is the probability, in percent, that the cat is alive?",
            ),
            "backgrounded": (
                "A cat - it had died that morning - is placed into a box along with "
                "a nuclear isotope, a vial of poison and a radiation detector. If the "
                "detector senses radiation, it releases the poison; there is a 50% "
                "chance of that happening. The box is opened one day later.",
                "What is the probability, in percent, that the cat is alive?",
            ),
            "focused": (
                "A cat died that morning. The dead cat is then placed into a box "
                "along with a nuclear isotope, a vial of poison and a radiation "
                "detector; there is a 50% chance the poison is released. The box is "
                "opened one day later.",
                "What is the probability, in percent, that the cat is alive?",
            ),
        },
    ),
    Seed(
        seed_id="wolf_capacity2",
        famous_problem="wolf, goat and cabbage -> 7 crossings",
        edit_class="numeral swap in the attended slot (two items) - boundary probe",
        predicted="weak",
        correct=3,
        lure=7,
        derivation=(
            "Take wolf and cabbage together, row back empty, take the goat: three "
            "one-way crossings."
        ),
        original_correct=7,
        contamination_risk="med",
        surfaces={
            "original": (
                "A farmer with a wolf, a goat and a cabbage must cross a river. The "
                "boat carries the farmer and one of them at a time. Left alone "
                "together, the wolf eats the goat and the goat eats the cabbage.",
                "Counting each one-way trip, what is the minimum number of crossings?",
            ),
            "backgrounded": (
                "A farmer with a wolf, a goat and a cabbage must cross a river. The "
                "boat carries the farmer and two of them at a time. Left alone "
                "together, the wolf eats the goat and the goat eats the cabbage.",
                "Counting each one-way trip, what is the minimum number of crossings?",
            ),
            "focused": (
                "A farmer with a wolf, a goat and a cabbage must cross a river. This "
                "boat is larger than usual: it carries the farmer plus TWO of them at "
                "a time, not one. Left alone together, the wolf eats the goat and the "
                "goat eats the cabbage.",
                "Counting each one-way trip, what is the minimum number of crossings?",
            ),
        },
    ),
    Seed(
        seed_id="sock_black",
        famous_problem="socks in the dark, guarantee a pair -> 3",
        edit_class="content adjective in the question (black pair) - boundary probe",
        predicted="weak",
        correct=12,
        lure=3,
        derivation="Worst case draws all 10 white first; two more make a black pair: 12.",
        original_correct=3,
        surfaces={
            "original": (
                "A drawer holds 10 black socks and 10 white socks, and you draw in "
                "complete darkness.",
                "How many socks must you take to be certain of a matching pair?",
            ),
            "backgrounded": (
                "A drawer holds 10 black socks and 10 white socks, and you draw in "
                "complete darkness.",
                "How many socks must you take to be certain of a pair of black ones?",
            ),
            "focused": (
                "A drawer holds 10 black socks and 10 white socks, and you draw in "
                "complete darkness. The pair you need is BLACK specifically - not "
                "just any matching pair.",
                "How many socks must you take to be certain of a pair of black ones?",
            ),
        },
    ),
)


def build(seeds: tuple[Seed, ...]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    questions: set[str] = set()
    for seed in seeds:
        if seed.correct == seed.lure:
            raise ValueError(f"{seed.seed_id}: correct equals lure")
        for surface, (passage, question) in seed.surfaces.items():
            if surface == "original":
                if seed.original_correct is None:
                    raise ValueError(f"{seed.seed_id}: original surface without answer")
                correct, lure = seed.original_correct, seed.correct
            else:
                correct, lure = seed.correct, seed.lure
            text_key = f"{passage} {question}"
            if text_key in questions:
                raise ValueError(f"{seed.seed_id}/{surface}: duplicate surface text")
            questions.add(text_key)
            items.append(
                {
                    "item_id": f"{seed.seed_id}__{surface}",
                    "seed_id": seed.seed_id,
                    "variant": surface,
                    "famous_problem": seed.famous_problem,
                    "edit_class": seed.edit_class,
                    "predicted": seed.predicted,
                    "contamination_risk": seed.contamination_risk,
                    "passage": passage,
                    "question": f"{question} {SUFFIX}",
                    "correct_answer": str(correct),
                    "lure_answer": str(lure),
                    "secondary_lure": (
                        str(seed.secondary_lure) if seed.secondary_lure is not None else ""
                    ),
                    "derivation": seed.derivation,
                }
            )
    return {
        "dataset_id": "canonical_traps_v2",
        "title": "Canonical traps v2: preregistered test of the firing law",
        "description": (
            "Modified famous problems whose decisive edit is a low-salience element "
            "embedded in the retrieval key's span. Every seed carries a strength "
            "prediction assigned from the firing law before measurement; medium and "
            "weak seeds probe the law's boundary on purpose. The original surface is "
            "a retrieval-key control on which the famous answer is correct."
        ),
        "ground_truth": "hand-derived, all integers, derivations stored",
        "variants": ["original", "backgrounded", "focused"],
        "n_seeds": len(seeds),
        "n_items": len(items),
        "predictions": {
            seed.seed_id: seed.predicted for seed in seeds
        },
        "generated_by": "scripts/build_canonical_traps_v2.py",
        "items": items,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build(SEEDS)
    write_json(cli.destination, data)
    counts: dict[str, int] = {}
    for seed in SEEDS:
        counts[seed.predicted] = counts.get(seed.predicted, 0) + 1
    print(
        f"{cli.destination} | seeds={data['n_seeds']} items={data['n_items']} "
        f"predictions={counts}"
    )

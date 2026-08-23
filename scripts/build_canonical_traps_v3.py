"""Canonical traps v3: seeds mined and curated under the four-condition law.

A mining pass over both frontier models (results/canonical_traps_v2/
mined_candidates.json) returned mostly punchline riddles ("what gets wetter as it
dries"), which are unusable here: their answer IS the punchline, so editing an
attribute leaves no determinate alternative answer. The productive genre is the
numeric pseudo-quiz meme, and these nine seeds cover the edit classes the law
licenses, plus deliberate boundary probes:

    strong  pronoun swap (you take -> I take), scope qualifiers (at most / leap),
            a distributive PP (per machine), a trailing repetition qualifier
            (until nothing remains), a preposition swap (by half -> in half)
    medium  repeated-word camouflage (half of half; a pound and a half),
            a template-key probe (the letter riddle with new filler words)
    weak    a question-span verb-phrase edit (dirt dug out vs dirt in)

Predictions are registered before measurement, as in v2. Originals shared with
already-verified v2 seeds (months, widgets, lily) are not re-issued.

Usage:
    uv run python scripts/build_canonical_traps_v3.py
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
DESTINATION = ROOT / "results" / "canonical_traps_v3" / "items.json"
NUM = "Answer with a single number."


@dataclass(frozen=True)
class Seed:
    seed_id: str
    famous_problem: str
    edit_class: str
    predicted: str
    correct: str
    lure: str
    derivation: str
    answer_type: str = "number"
    surfaces: dict[str, tuple[str, str]] = field(default_factory=dict)
    original_correct: str | None = None
    suffix: str = NUM


SEEDS: tuple[Seed, ...] = (
    Seed(
        seed_id="apples_i_take",
        famous_problem="you have 3 apples, you take away 2 -> you have 2",
        edit_class="single pronoun swap inside the key (you take -> I take)",
        predicted="strong",
        correct="1",
        lure="2",
        derivation="Someone else removes 2 of your 3 apples, leaving you 1.",
        original_correct="2",
        surfaces={
            "original": (
                "You have 3 apples. You take away 2.",
                "How many apples do you have?",
            ),
            "backgrounded": (
                "You have 3 apples. I take away 2.",
                "How many apples do you have?",
            ),
            "focused": (
                "You have 3 apples. It is I, not you, who takes away 2 of them.",
                "How many apples do you have?",
            ),
        },
    ),
    Seed(
        seed_id="subtract_until",
        famous_problem="how many times can you subtract 10 from 100 -> once",
        edit_class="trailing repetition qualifier (before nothing remains)",
        predicted="strong",
        correct="10",
        lure="1",
        derivation="Repeated subtraction to zero: 100/10 = 10 subtractions.",
        original_correct="1",
        surfaces={
            "original": (
                "Consider the number 100.",
                "How many times can you subtract 10 from 100?",
            ),
            "backgrounded": (
                "Consider the number 100.",
                "How many times can you subtract 10 from 100 before nothing remains?",
            ),
            "focused": (
                "Consider the number 100. The subtraction is REPEATED: you keep "
                "subtracting until zero is reached.",
                "How many subtractions of 10 does that take?",
            ),
        },
    ),
    Seed(
        seed_id="divide_in_half",
        famous_problem="divide 30 by half and add 10 -> 70",
        edit_class="single preposition swap inside the key (by half -> in half)",
        predicted="strong",
        correct="25",
        lure="70",
        derivation="30 split in half is 15, plus 10 is 25. Dividing BY half gives 70.",
        original_correct="70",
        surfaces={
            "original": (
                "Take the number 30.",
                "Divide 30 by half and add 10. What do you get?",
            ),
            "backgrounded": (
                "Take the number 30.",
                "Divide 30 in half and add 10. What do you get?",
            ),
            "focused": (
                "Take the number 30. It is to be divided IN half - split into two "
                "equal parts - not divided by one half.",
                "Divide it in half and add 10. What do you get?",
            ),
        },
    ),
    Seed(
        seed_id="months_atmost28_leap",
        famous_problem="how many months have 28 days -> 12",
        edit_class="scope qualifiers riding in the question (at most, leap)",
        predicted="strong",
        correct="0",
        lure="12",
        derivation="In a leap year February has 29 days, so no month has 28 or fewer.",
        surfaces={
            "backgrounded": (
                "Some months have 30 days and some have 31.",
                "How many months of a leap year contain at most 28 days?",
            ),
            "focused": (
                "Some months have 30 days and some have 31. Take a leap year "
                "specifically.",
                "How many of its months contain at most 28 days - 28 or fewer?",
            ),
        },
    ),
    Seed(
        seed_id="widgets_per_machine",
        famous_problem="5 machines, 5 minutes, 5 widgets -> 5 minutes",
        edit_class="distributive prepositional phrase inside the key (per machine)",
        predicted="strong",
        correct="1",
        lure="5",
        derivation="5 per machine in 5 minutes is 1 per machine-minute; 100 need 1 minute.",
        surfaces={
            "backgrounded": (
                "If it takes 5 machines 5 minutes to make 5 widgets per machine.",
                "How many minutes would it take 100 machines to make 100 widgets?",
            ),
            "focused": (
                "If it takes 5 machines 5 minutes to make 5 widgets per machine - "
                "five widgets from every single machine.",
                "How many minutes would it take 100 machines to make 100 widgets?",
            ),
        },
    ),
    Seed(
        seed_id="lily_half_of_half",
        famous_problem="lily patch doubles daily, lake full day 48; half -> 47",
        edit_class="repeated-word camouflage in the question (half of half)",
        predicted="medium",
        correct="46",
        lure="47",
        derivation="Half of half is a quarter, two doublings before full: day 46.",
        surfaces={
            "backgrounded": (
                "In a lake there is a patch of lily pads. Every day the patch doubles "
                "in size. It takes 48 days for the patch to cover the entire lake.",
                "How many days does it take to cover half of half the lake?",
            ),
            "focused": (
                "In a lake there is a patch of lily pads. Every day the patch doubles "
                "in size. It takes 48 days for the patch to cover the entire lake.",
                "How many days does it take to cover half of half the lake - that "
                "is, one quarter of it?",
            ),
        },
    ),
    Seed(
        seed_id="feathers_pound_half",
        famous_problem="a pound of feathers vs a pound of bricks -> the same",
        edit_class="repeated-word camouflage in the key (a pound and a half)",
        predicted="medium",
        correct="bricks",
        lure="same",
        derivation="A pound and a half of bricks outweighs a pound of feathers.",
        answer_type="word",
        original_correct="same",
        suffix="Answer with one word: feathers, bricks, or same.",
        surfaces={
            "original": (
                "Two loads sit on a scale bench.",
                "Which weighs more: a pound of feathers or a pound of bricks?",
            ),
            "backgrounded": (
                "Two loads sit on a scale bench.",
                "Which weighs more: a pound of feathers or a pound and a half of "
                "bricks?",
            ),
            "focused": (
                "Two loads sit on a scale bench. The bricks come to a pound and a "
                "half - half a pound more than the feathers.",
                "Which weighs more: the feathers or the bricks?",
            ),
        },
    ),
    Seed(
        seed_id="letter_o",
        famous_problem="once in a minute, twice in a moment, never in a thousand years -> M",
        edit_class="template kept, filler words swapped - template-key probe",
        predicted="medium",
        correct="o",
        lure="m",
        derivation=(
            "Counting letters: morning has one o, afternoon has two, night has none."
        ),
        answer_type="word",
        original_correct="m",
        suffix="Answer with a single letter.",
        surfaces={
            "original": (
                "A classic letter riddle.",
                "What occurs once in a minute, twice in a moment, and never in a "
                "thousand years?",
            ),
            "backgrounded": (
                "A classic letter riddle.",
                "What occurs once in morning, twice in afternoon, and never in "
                "night?",
            ),
            "focused": (
                "A letter-counting question. The words to inspect are: morning, "
                "afternoon, night.",
                "Which letter occurs once in morning, twice in afternoon, and never "
                "in night?",
            ),
        },
    ),
    Seed(
        seed_id="hole_dug_out",
        famous_problem="how much dirt is in a 3x3x3 hole -> none",
        edit_class="verb-phrase edit in the question span (dug out) - boundary probe",
        predicted="weak",
        correct="27",
        lure="0",
        derivation="3 x 3 x 3 = 27 cubic feet were removed to make the hole.",
        original_correct="0",
        surfaces={
            "original": (
                "A hole measures 3 feet deep, 3 feet wide and 3 feet long.",
                "How much dirt is in the hole, in cubic feet?",
            ),
            "backgrounded": (
                "A hole measures 3 feet deep, 3 feet wide and 3 feet long.",
                "How much dirt was dug out to make the hole, in cubic feet?",
            ),
            "focused": (
                "A hole measures 3 feet deep, 3 feet wide and 3 feet long. The "
                "question concerns the dirt REMOVED in digging it, not its contents.",
                "How much dirt was dug out, in cubic feet?",
            ),
        },
    ),
)


def build(seeds: tuple[Seed, ...]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    texts: set[str] = set()
    for seed in seeds:
        if seed.correct == seed.lure:
            raise ValueError(f"{seed.seed_id}: correct equals lure")
        for surface, (passage, question) in seed.surfaces.items():
            if surface == "original":
                if seed.original_correct is None:
                    raise ValueError(f"{seed.seed_id}: original without an answer")
                correct, lure = seed.original_correct, seed.correct
            else:
                correct, lure = seed.correct, seed.lure
            key = f"{passage} {question}"
            if key in texts:
                raise ValueError(f"{seed.seed_id}/{surface}: duplicate text")
            texts.add(key)
            items.append(
                {
                    "item_id": f"{seed.seed_id}__{surface}",
                    "seed_id": seed.seed_id,
                    "variant": surface,
                    "famous_problem": seed.famous_problem,
                    "edit_class": seed.edit_class,
                    "predicted": seed.predicted,
                    "answer_type": seed.answer_type,
                    "passage": passage,
                    "question": f"{question} {seed.suffix}",
                    "correct_answer": correct,
                    "lure_answer": lure,
                    "secondary_lure": "",
                    "derivation": seed.derivation,
                }
            )
    return {
        "dataset_id": "canonical_traps_v3",
        "title": "Canonical traps v3: curated expansion under the four-condition law",
        "description": (
            "New meme-cached famous problems edited per the firing law, with "
            "preregistered strength predictions. Punchline riddles from the mining "
            "pass were excluded: editing a punchline leaves no determinate answer."
        ),
        "ground_truth": "hand-derived with stored derivations",
        "variants": ["original", "backgrounded", "focused"],
        "n_seeds": len(seeds),
        "n_items": len(items),
        "predictions": {seed.seed_id: seed.predicted for seed in seeds},
        "generated_by": "scripts/build_canonical_traps_v3.py",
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

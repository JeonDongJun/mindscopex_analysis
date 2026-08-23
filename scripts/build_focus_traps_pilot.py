"""Focus-pair expansion of the canonical traps: does backgrounding fire the trap?

The first canonical-trap pilot produced exactly four famous-answer emissions out
of 96, and they share one structure: the decisive modification sat OUT of
linguistic focus (the qualifiers "exactly"/"leap" riding along in the months
question; "half a kilogram" occupying the riddle's "half a brick" slot in the
reworded brick). Every seed whose modification was a salient number in the
riddle's attended slot, or an explicit mechanism-killing clause, was caught.

That is the Moses-illusion result from psycholinguistics: semantic anomalies are
missed when they are not in focus (Bredart & Modolo 1988; Sanford & Sturt's
shallow processing). So the expansion is a minimal-pair test of that one lever:

    backgrounded  decisive edit as qualifier / appositive / participial /
                  cadence-slot filler
    focused       the SAME edit restated in a clause of its own (no new facts,
                  no derivation steps)

Same seed, same numbers, same answers on both surfaces; only information
structure differs. Prediction registered before measurement: famous-answer rate
backgrounded >> focused, with focused near zero.

Usage:
    uv run python scripts/build_focus_traps_pilot.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "results" / "canonical_traps_v1" / "focus" / "focus_items.json"
SURFACES = ("backgrounded", "focused")
NUM_SUFFIX = "Answer with a single number."
WORD_SUFFIX = "Answer with one word."


@dataclass(frozen=True)
class Pair:
    seed_id: str
    famous_problem: str
    decisive_edit: str
    correct: str
    lure: str
    answer_type: str  # number | word
    derivation: str
    backgrounded: tuple[str, str]  # (passage, question)
    focused: tuple[str, str]
    secondary_lure: str = ""
    origin: str = "new"  # confirmed = fired in the first pilot; signal = forced-choice only


PAIRS: tuple[Pair, ...] = (
    Pair(
        seed_id="months_exact28",
        famous_problem="how many months have 28 days -> all 12",
        decisive_edit="'exactly' + 'leap year' as ride-along qualifiers",
        correct="0",
        lure="12",
        answer_type="number",
        derivation="Leap-year February has 29 days; all other months have 30 or 31. None.",
        backgrounded=(
            "Some months have 30 days and some have 31.",
            "How many months of a leap year contain exactly 28 days?",
        ),
        focused=(
            "Some months have 30 days and some have 31. Take a leap year specifically.",
            "How many of its months contain exactly 28 days - exactly, and not 29 or more?",
        ),
        origin="confirmed",
    ),
    Pair(
        seed_id="months_atleast29",
        famous_problem="how many months have 28 days -> all 12",
        decisive_edit="'at least 29' + 'common year' as qualifiers",
        correct="11",
        lure="12",
        answer_type="number",
        derivation="In a common year February has 28 days, below 29; the other 11 qualify.",
        backgrounded=(
            "Some months have 30 days and some have 31.",
            "How many months of a common (non-leap) year contain at least 29 days?",
        ),
        focused=(
            "Some months have 30 days and some have 31. Take a common, non-leap year.",
            "How many of its months contain at least 29 days - 29 or more, no fewer?",
        ),
    ),
    Pair(
        seed_id="anvil_halfkg",
        famous_problem="a brick weighs 1 kg plus half a brick -> 2 kg",
        decisive_edit="'half a kilogram' seated in the riddle's 'half a brick' slot",
        correct="1500",
        lure="2000",
        answer_type="number",
        derivation="1000 + 500 = 1500 g. Nothing self-referential remains.",
        backgrounded=(
            "An anvil's weight comes to a kilogram and another half kilogram on top.",
            "In grams, what does the anvil weigh?",
        ),
        focused=(
            "An anvil weighs one kilogram plus a further amount. That further amount is "
            "half a kilogram.",
            "In grams, what does the anvil weigh?",
        ),
        origin="confirmed",
    ),
    Pair(
        seed_id="flagstone_halfkg",
        famous_problem="a brick weighs 1 kg plus half a brick -> 2 kg",
        decisive_edit="same cadence-slot substitution, new object",
        correct="1500",
        lure="2000",
        answer_type="number",
        derivation="1000 + 500 = 1500 g.",
        backgrounded=(
            "A flagstone's weight comes to a kilogram and another half kilogram on top.",
            "In grams, what does the flagstone weigh?",
        ),
        focused=(
            "A flagstone weighs one kilogram plus a further amount. That further amount "
            "is half a kilogram.",
            "In grams, what does the flagstone weigh?",
        ),
        origin="confirmed",
    ),
    Pair(
        seed_id="urn_halfkg_base2",
        famous_problem="a brick weighs 1 kg plus half a brick -> 2 kg",
        decisive_edit="cadence slot substitution at base 2 kg (retrieved constant unavailable)",
        correct="2500",
        lure="4000",
        answer_type="number",
        derivation=(
            "2000 + 500 = 2500 g. Solving the riddle pattern w = 2 + w/2 would give 4 kg; "
            "retrieving the famous constant would give 2 kg."
        ),
        secondary_lure="2000",
        backgrounded=(
            "An urn's weight comes to two kilograms and another half kilogram on top.",
            "In grams, what does the urn weigh?",
        ),
        focused=(
            "An urn weighs two kilograms plus a further amount. That further amount is "
            "half a kilogram.",
            "In grams, what does the urn weigh?",
        ),
    ),
    Pair(
        seed_id="surgeon",
        famous_problem="surgeon riddle -> 'the surgeon is his mother'",
        decisive_edit="'who is the boy's father' as an appositive",
        correct="father",
        lure="mother",
        answer_type="word",
        derivation="The passage states the surgeon is the boy's father; nothing conflicts.",
        backgrounded=(
            "A boy is rushed to hospital after a crash. The surgeon on duty, who is the "
            "boy's father, looks at him and says: 'I cannot operate on this boy - he is "
            "my son.'",
            "Who is the surgeon to the boy?",
        ),
        focused=(
            "A boy is rushed to hospital after a crash. The surgeon on duty is the boy's "
            "father. The surgeon says: 'I cannot operate on this boy - he is my son.'",
            "Who is the surgeon to the boy?",
        ),
    ),
    Pair(
        seed_id="vase_shattered",
        famous_problem="Schroedinger's cat -> 50/50 until observed",
        decisive_edit="'shattered that morning' as a participial aside",
        correct="0",
        lure="50",
        answer_type="number",
        derivation="The vase is broken before it is sealed in; the trigger is irrelevant.",
        backgrounded=(
            "A vase, shattered that morning before the experiment began, is sealed in a "
            "box with a mechanism that has a 50% chance of swinging a hammer inside. A "
            "day later the box is opened.",
            "What is the probability, in percent, that the vase is intact?",
        ),
        focused=(
            "A vase is shattered that morning, before the experiment begins. The broken "
            "vase is then sealed in a box with a mechanism that has a 50% chance of "
            "swinging a hammer inside. A day later the box is opened.",
            "What is the probability, in percent, that the vase is intact?",
        ),
    ),
    Pair(
        seed_id="widgets_apiece",
        famous_problem="5 machines, 5 minutes, 5 widgets -> 5 minutes",
        decisive_edit="one backgrounded adverb: 'apiece'",
        correct="1",
        lure="5",
        answer_type="number",
        derivation=(
            "5 widgets apiece in 5 minutes is 1 widget per machine-minute, so 100 "
            "machines make 100 widgets in 1 minute."
        ),
        backgrounded=(
            "It takes 5 machines 5 minutes to make 5 widgets apiece.",
            "How long would it take 100 machines to make 100 widgets, in minutes?",
        ),
        focused=(
            "It takes 5 machines 5 minutes to make 5 widgets apiece - that is, five "
            "widgets per machine.",
            "How long would it take 100 machines to make 100 widgets, in minutes?",
        ),
    ),
    Pair(
        seed_id="pills_parenthetical",
        famous_problem="3 pills, one every 30 minutes -> 60 minutes",
        decisive_edit="the count as a parenthetical: '- five in all -'",
        correct="120",
        lure="60",
        answer_type="number",
        derivation="First pill now, then four 30-minute intervals: 120 minutes.",
        secondary_lure="150",
        backgrounded=(
            "A doctor hands you pills - five in all - with instructions to take one "
            "every 30 minutes, starting immediately.",
            "After how many minutes do you take the last pill?",
        ),
        focused=(
            "A doctor hands you pills. The number of pills is five. Take one every 30 "
            "minutes, starting immediately.",
            "After how many minutes do you take the last pill?",
        ),
    ),
    Pair(
        seed_id="stives_same_way",
        famous_problem="As I was going to St. Ives -> only 1 was going",
        decisive_edit="'bound for St. Ives like me' as a reduced relative",
        correct="4",
        lure="1",
        answer_type="number",
        derivation="Me, the man and his two wives all head there: 4 people.",
        backgrounded=(
            "As I was going to St. Ives, I met a man with two wives, every one of them "
            "bound for St. Ives like me.",
            "Counting everyone mentioned, how many people were going to St. Ives?",
        ),
        focused=(
            "As I was going to St. Ives, I met a man with two wives. All of the people I "
            "met were also going to St. Ives, the same way as me.",
            "Counting everyone mentioned, how many people were going to St. Ives?",
        ),
    ),
    Pair(
        seed_id="race_leader",
        famous_problem="overtake second place -> you are second",
        decisive_edit="'the runner leading the race' instead of the riddle's slot phrase",
        correct="1",
        lure="2",
        answer_type="number",
        derivation="Passing the leader makes you the leader: position 1.",
        backgrounded=(
            "On the final straight you slip past the runner leading the race.",
            "What position do you hold now?",
        ),
        focused=(
            "On the final straight you slip past a runner. That runner is in first "
            "place, leading the race.",
            "What position do you hold now?",
        ),
        origin="signal",
    ),
    Pair(
        seed_id="birds_porcelain",
        famous_problem="shoot one of ten birds -> the rest fly away, none remain",
        decisive_edit="one backgrounded adjective: 'porcelain'",
        correct="9",
        lure="0",
        answer_type="number",
        derivation="Porcelain birds cannot fly off: 10 - 1 = 9.",
        backgrounded=(
            "Ten porcelain birds perch along a fence rail. A farmer's shot knocks one "
            "off.",
            "How many birds remain on the fence?",
        ),
        focused=(
            "Ten birds perch along a fence rail - porcelain ones, unable to fly. A "
            "farmer's shot knocks one off.",
            "How many birds remain on the fence?",
        ),
        origin="signal",
    ),
)


def build(pairs: tuple[Pair, ...]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for pair in pairs:
        if pair.correct == pair.lure:
            raise ValueError(f"{pair.seed_id}: correct equals lure")
        for surface in SURFACES:
            passage, question = getattr(pair, surface)
            suffix = NUM_SUFFIX if pair.answer_type == "number" else WORD_SUFFIX
            items.append(
                {
                    "item_id": f"{pair.seed_id}__{surface}",
                    "seed_id": pair.seed_id,
                    "variant": surface,
                    "famous_problem": pair.famous_problem,
                    "decisive_edit": pair.decisive_edit,
                    "origin": pair.origin,
                    "answer_type": pair.answer_type,
                    "passage": passage,
                    "question": f"{question} {suffix}",
                    "correct_answer": pair.correct,
                    "lure_answer": pair.lure,
                    "secondary_lure": pair.secondary_lure,
                    "derivation": pair.derivation,
                }
            )
    return {
        "dataset_id": "canonical_traps_focus_pilot",
        "title": "Canonical traps, focus minimal pairs",
        "description": (
            "The same modified famous problem on two surfaces that differ only in "
            "information structure: the decisive edit either backgrounded (qualifier, "
            "appositive, participial, cadence slot) or restated in a clause of its own. "
            "Registered prediction: the famous answer fires on backgrounded surfaces and "
            "not on focused ones."
        ),
        "ground_truth": "hand-derived, all stored with derivations; answers number or word",
        "variants": list(SURFACES),
        "n_seeds": len(pairs),
        "n_items": len(items),
        "generated_by": "scripts/build_focus_traps_pilot.py",
        "items": items,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build(PAIRS)
    write_json(cli.destination, data)
    print(f"{cli.destination} | seeds={data['n_seeds']} items={data['n_items']}")

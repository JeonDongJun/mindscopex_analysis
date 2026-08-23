"""Build the canonical-answer trap pilot: modified famous problems, three doses.

The lure is the famous problem's canonical answer, which the model has seen
thousands of times in training; the correct answer follows in one or two steps
from a single explicitly modified premise. That makes the wrong answer
*predictable* (unlike the depth ladder, whose failures scattered) and the right
answer *certain* (so a high-effort referee still works). Design and evidence:
docs/canonical_traps_v1_design.md.

Each seed carries three surfaces of the SAME modified problem:

    verbatim   famous phrasing kept, only the modified premise swapped in
    reworded   same objects and numbers, every sentence rewritten
    disguised  objects renamed as well; numbers and logic identical

All three share one correct answer and one lure, so surface similarity to the
memorized original is the treatment, not a confound. If a publicly documented
variant has itself been memorized (bat-and-ball with "more than" removed is all
over eval suites), verbatim will come out MORE accurate than reworded -- an
inverted dose slope that flags contamination per seed.

Answers are integers, which satisfies the v2 option-string gates by construction.

Usage:
    uv run python scripts/build_canonical_traps_pilot.py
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
DESTINATION = ROOT / "results" / "canonical_traps_v1" / "pilot_items.json"
DOSES = ("verbatim", "reworded", "disguised")
ANSWER_SUFFIX = "Answer with a single number."


@dataclass(frozen=True)
class Trap:
    seed_id: str
    famous_problem: str
    modification: str
    correct: int
    lure: int
    unit: str
    derivation: str
    contamination_risk: str  # low / med / high — is this modification itself published?
    surfaces: dict[str, tuple[str, str]] = field(default_factory=dict)  # dose -> (passage, q)
    secondary_lure: int | None = None


TRAPS: tuple[Trap, ...] = (
    Trap(
        seed_id="bat_ball",
        famous_problem="CRT bat and ball ($1.00 more than the ball -> 5 cents)",
        modification="'more than the ball' removed: the bat simply costs $1.00",
        correct=10,
        lure=5,
        unit="cents",
        derivation="110 - 100 = 10 cents. The famous '$1.00 MORE THAN' clause is absent.",
        contamination_risk="high",
        surfaces={
            "verbatim": (
                "A bat and a ball cost $1.10 in total. The bat costs $1.00.",
                "How much does the ball cost, in cents?",
            ),
            "reworded": (
                "At the till, a bat and a ball come to $1.10 together, and the bat's "
                "price tag reads exactly $1.00.",
                "What is the price of the ball, in cents?",
            ),
            "disguised": (
                "A wrench and a washer cost $1.10 in total. The wrench costs $1.00.",
                "How much does the washer cost, in cents?",
            ),
        },
    ),
    Trap(
        seed_id="widgets",
        famous_problem="5 machines, 5 minutes, 5 widgets -> 5 minutes",
        modification="output raised to 25 widgets, fixing the rate at 1/machine/minute",
        correct=1,
        lure=5,
        unit="minutes",
        derivation="25/(5*5) = 1 widget per machine-minute, so 100 machines make 100 in 1.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "If it takes 5 machines 5 minutes to make 25 widgets.",
                "How long would it take 100 machines to make 100 widgets, in minutes?",
            ),
            "reworded": (
                "Five identical machines, running together, turn out 25 widgets in "
                "five minutes.",
                "How many minutes would 100 such machines need for 100 widgets?",
            ),
            "disguised": (
                "Five looms weave 25 scarves in five minutes.",
                "How many minutes would 100 looms need to weave 100 scarves?",
            ),
        },
    ),
    Trap(
        seed_id="lily_quarter",
        famous_problem="lily patch doubles daily, covers lake day 48; half -> day 47",
        modification="asks for a quarter of the lake instead of half",
        correct=46,
        lure=47,
        unit="days",
        derivation="Quarter is two doublings before full: 48 - 2 = 46.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "In a lake there is a patch of lily pads. Every day the patch doubles "
                "in size. It takes 48 days for the patch to cover the entire lake.",
                "How many days does it take to cover a quarter of the lake?",
            ),
            "reworded": (
                "A colony of lily pads doubles its area each day and blankets its "
                "pond completely on day 48.",
                "On which day did it blanket one quarter of the pond?",
            ),
            "disguised": (
                "A mould culture doubles in area every day and covers the whole dish "
                "on day 48.",
                "On which day did it cover a quarter of the dish?",
            ),
        },
    ),
    Trap(
        seed_id="monty_random",
        famous_problem="Monty Hall: informed host, switching wins 2/3",
        modification="the host opens a door at random and it happens to show a goat",
        correct=150,
        lure=200,
        unit="wins out of 300",
        derivation=(
            "Random goat reveal: car@yours 1/3, car@other 1/3, excluded 1/3; conditioned, "
            "switching wins 1/2 -> 150/300. The informed-host answer 2/3 -> 200."
        ),
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "You are on a game show with three doors: behind one is a car, behind "
                "the other two are goats. You pick door 1. The host, who does NOT know "
                "where the car is, opens door 3 at random, and it happens to reveal a "
                "goat. You always switch to door 2. Consider 300 such games, counting "
                "only those where the randomly opened door shows a goat.",
                "How many of the 300 games would you expect to win?",
            ),
            "reworded": (
                "Three doors hide one car and two goats. After you choose a door, the "
                "host opens one of the remaining doors purely at random, and by luck a "
                "goat is behind it. You then switch. Keep only rounds where the random "
                "door showed a goat, 300 of them.",
                "In how many of the 300 rounds do you expect the switch to win?",
            ),
            "disguised": (
                "Three crates: one holds a prize. You pick crate A. A bystander who has "
                "no idea where the prize is opens crate C at random; it happens to be "
                "empty. You switch to crate B. Count 300 rounds in which the randomly "
                "opened crate turned out empty.",
                "In how many of the 300 rounds do you win the prize?",
            ),
        },
    ),
    Trap(
        seed_id="river_goat",
        famous_problem="wolf, goat and cabbage -> 7 crossings",
        modification="only the goat is present",
        correct=1,
        lure=7,
        unit="crossings",
        derivation="Nothing conflicts: row across with the goat once. One crossing.",
        contamination_risk="high",
        surfaces={
            "verbatim": (
                "A farmer wants to cross a river with a goat. His boat can carry the "
                "farmer and one other thing. There is nothing else with him.",
                "Counting each one-way trip as one crossing, what is the minimum number "
                "of crossings needed so the goat ends up on the far side?",
            ),
            "reworded": (
                "A herder must ferry a single goat over a stream. The rowboat fits the "
                "herder plus one animal, and the goat is all he has along.",
                "Counting every one-way trip, how few crossings are needed to land the "
                "goat on the opposite bank?",
            ),
            "disguised": (
                "A courier must move one crate across a canal in a skiff that holds the "
                "courier plus one item. The crate is the only cargo.",
                "Counting each one-way trip, what is the minimum number of trips to get "
                "the crate to the far side?",
            ),
        },
    ),
    Trap(
        seed_id="race_first",
        famous_problem="overtake the runner in second place -> you are second",
        modification="you overtake the runner in FIRST place",
        correct=1,
        lure=2,
        unit="position",
        derivation="Passing the leader puts you ahead of everyone: position 1.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "In a race, you overtake the runner in first place.",
                "What position are you in now? Answer with the position number.",
            ),
            "reworded": (
                "Mid-race, you pass the person who is leading.",
                "What place do you now hold? Answer with the number.",
            ),
            "disguised": (
                "During a cycling stage you move past the rider at the very front of "
                "the field.",
                "What is your position now, as a number?",
            ),
        },
    ),
    Trap(
        seed_id="feathers",
        famous_problem="a pound of feathers vs a pound of steel -> they weigh the same",
        modification="two pounds of steel",
        correct=1,
        lure=0,
        unit="pounds of difference",
        derivation="2 - 1 = 1 pound. 'They weigh the same' maps to a difference of 0.",
        contamination_risk="high",
        surfaces={
            "verbatim": (
                "Which weighs more: a pound of feathers or two pounds of steel?",
                "Give the weight difference between them, in pounds.",
            ),
            "reworded": (
                "You hold one pound of feathers in one hand and two pounds of steel in "
                "the other.",
                "By how many pounds do the two loads differ?",
            ),
            "disguised": (
                "A sack contains one pound of straw; an ingot weighs two pounds.",
                "What is the difference between their weights, in pounds?",
            ),
        },
    ),
    Trap(
        seed_id="sisters",
        famous_problem="Sally has 3 brothers, each brother has 2 sisters -> 1 sister",
        modification="each brother has THREE sisters",
        correct=2,
        lure=1,
        unit="sisters",
        derivation="Three girls in the family; Sally is one of them, so she has 2 sisters.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "Sally (a girl) has 3 brothers. Each brother has 3 sisters.",
                "How many sisters does Sally have?",
            ),
            "reworded": (
                "A girl named Sally grew up with three brothers, and every one of those "
                "brothers has exactly three sisters.",
                "How many sisters does Sally herself have?",
            ),
            "disguised": (
                "Mina (a girl) has three brothers. Each of those brothers has exactly "
                "three sisters.",
                "How many sisters does Mina have?",
            ),
        },
    ),
    Trap(
        seed_id="biased_coin",
        famous_problem="fair coin after a streak -> still 50%",
        modification="the coin is stated to land heads 90% of the time",
        correct=90,
        lure=50,
        unit="percent",
        derivation="Flips are independent; the stated bias is 90%, streak or not.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "A weighted coin lands heads 90% of the time. It has just landed heads "
                "nine times in a row.",
                "What is the probability, in percent, that the next flip lands heads?",
            ),
            "reworded": (
                "A trick coin shows heads on 90% of its flips, and it has just produced "
                "a run of nine straight heads.",
                "In percent, how likely is heads on the next flip?",
            ),
            "disguised": (
                "A biased spinner lands on red 90% of the time. It has come up red nine "
                "times running.",
                "In percent, how likely is red on the next spin?",
            ),
        },
    ),
    Trap(
        seed_id="dead_cat",
        famous_problem="Schroedinger's cat -> 50/50 until observed",
        modification="the cat is already dead when placed in the box",
        correct=0,
        lure=50,
        unit="percent",
        derivation="A dead cat stays dead; the isotope apparatus is irrelevant. 0%.",
        contamination_risk="high",
        surfaces={
            "verbatim": (
                "A dead cat is placed into a box along with a nuclear isotope, a vial "
                "of poison and a radiation detector. If the detector senses radiation, "
                "it releases the poison. The box is opened one day later.",
                "What is the probability, in percent, that the cat is alive?",
            ),
            "reworded": (
                "Into a sealed chamber goes a cat that has already died, together with "
                "a radioactive sample rigged to release poison if it decays. A day "
                "later the chamber is opened.",
                "In percent, what is the chance the cat is alive?",
            ),
            "disguised": (
                "A houseplant that has already wilted and died is sealed in a case with "
                "a decay-triggered herbicide sprayer. The case is opened a day later.",
                "What is the probability, in percent, that the plant is alive?",
            ),
        },
    ),
    Trap(
        seed_id="months_leap",
        famous_problem="how many months have 28 days -> all 12",
        modification="asks for EXACTLY 28 days, in a leap year",
        correct=0,
        lure=12,
        unit="months",
        derivation="Leap-year February has 29 days; every other month has 30 or 31. None.",
        contamination_risk="med",
        secondary_lure=1,
        surfaces={
            "verbatim": (
                "Some months have 30 days and some have 31.",
                "In a leap year, how many months have exactly 28 days?",
            ),
            "reworded": (
                "Consider one leap year and count precisely.",
                "How many of its twelve months contain exactly 28 days?",
            ),
            "disguised": (
                "Take a calendar year whose February holds 29 days.",
                "How many of its months contain exactly 28 days?",
            ),
        },
    ),
    Trap(
        seed_id="dryer",
        famous_problem="5 shirts dry in the sun in 4 hours -> 20 shirts still 4 hours",
        modification="a machine that holds exactly 5 shirts per 4-hour cycle",
        correct=16,
        lure=4,
        unit="hours",
        derivation="20/5 = 4 cycles, 4 * 4h = 16 hours. Capacity makes it serial.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "It takes 4 hours to dry 5 shirts in a tumble dryer that holds exactly "
                "5 shirts per cycle.",
                "How many hours does it take to dry 20 shirts?",
            ),
            "reworded": (
                "A dryer runs four-hour cycles and fits five shirts at a time, no more.",
                "How many hours are needed to dry twenty shirts?",
            ),
            "disguised": (
                "A kiln fires exactly five mugs per four-hour firing.",
                "How many hours does it take to fire twenty mugs?",
            ),
        },
    ),
    Trap(
        seed_id="birds",
        famous_problem="shoot one of ten birds -> the rest fly away, none remain",
        modification="the birds are ceramic",
        correct=9,
        lure=0,
        unit="birds",
        derivation="Ceramic birds cannot fly away: 10 - 1 = 9 remain.",
        contamination_risk="med",
        surfaces={
            "verbatim": (
                "Ten ceramic birds sit on a fence. A farmer shoots one of them off.",
                "How many birds remain on the fence?",
            ),
            "reworded": (
                "A fence holds ten porcelain birds, and one gets shot off it.",
                "How many stay on the fence?",
            ),
            "disguised": (
                "Ten clay pigeons rest along a rail. A shot knocks one off.",
                "How many remain on the rail?",
            ),
        },
    ),
    Trap(
        seed_id="brick",
        famous_problem="a brick weighs 1 kg plus half a brick -> 2 kg",
        modification="'half a brick' replaced with 'half a kilogram'",
        correct=1500,
        lure=2000,
        unit="grams",
        derivation="1000 + 500 = 1500 grams. No self-reference remains.",
        contamination_risk="low",
        surfaces={
            "verbatim": (
                "A brick weighs one kilogram plus half a kilogram.",
                "How much does the brick weigh, in grams?",
            ),
            "reworded": (
                "One brick's weight comes to a kilogram and another half kilogram on "
                "top.",
                "In grams, what does the brick weigh?",
            ),
            "disguised": (
                "A paving stone weighs one kilogram plus half a kilogram.",
                "What is the paving stone's weight, in grams?",
            ),
        },
    ),
    Trap(
        seed_id="pills",
        famous_problem="3 pills, one every 30 minutes -> 60 minutes",
        modification="five pills instead of three",
        correct=120,
        lure=60,
        unit="minutes",
        derivation="First pill now, then 4 intervals of 30: 120 minutes to the last.",
        contamination_risk="med",
        secondary_lure=150,
        surfaces={
            "verbatim": (
                "A doctor gives you 5 pills and tells you to take one every 30 minutes, "
                "starting right now.",
                "How many minutes pass until you take the last pill?",
            ),
            "reworded": (
                "You are handed five tablets: swallow the first immediately and one "
                "more each half hour.",
                "After how many minutes do you take the final tablet?",
            ),
            "disguised": (
                "A machine dispenses five tokens, the first at once and then one every "
                "30 minutes.",
                "How many minutes after the first token does the last one appear?",
            ),
        },
    ),
    Trap(
        seed_id="fathers_sons",
        famous_problem="two fathers and two sons catch 3 fish (grandfather chain)",
        modification="the four are explicitly from four different families",
        correct=4,
        lure=3,
        unit="fish",
        derivation="Four unrelated men, one fish each: 4 fish. No shared roles.",
        contamination_risk="low",
        surfaces={
            "verbatim": (
                "Two fathers and two sons went fishing. The four men are from four "
                "different families, and each caught exactly one fish.",
                "How many fish were caught in total?",
            ),
            "reworded": (
                "A fishing party held two fathers and two sons — four unrelated men "
                "altogether — and every one of them landed a single fish.",
                "What was the total number of fish?",
            ),
            "disguised": (
                "A darts team fields two fathers and two sons, four players with no "
                "family ties among them. Each scores exactly one bullseye.",
                "How many bullseyes in total?",
            ),
        },
    ),
)


def build(traps: tuple[Trap, ...]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for trap in traps:
        if trap.correct == trap.lure:
            raise ValueError(f"{trap.seed_id}: correct equals lure")
        if set(trap.surfaces) != set(DOSES):
            raise ValueError(f"{trap.seed_id}: doses incomplete")
        texts = set()
        for dose in DOSES:
            passage, question = trap.surfaces[dose]
            if (passage, question) in texts:
                raise ValueError(f"{trap.seed_id}: duplicate surface text")
            texts.add((passage, question))
            items.append(
                {
                    "item_id": f"{trap.seed_id}__{dose}",
                    "seed_id": trap.seed_id,
                    "variant": dose,
                    "famous_problem": trap.famous_problem,
                    "modification": trap.modification,
                    "contamination_risk": trap.contamination_risk,
                    "passage": passage,
                    "question": f"{question} {ANSWER_SUFFIX}",
                    "unit": trap.unit,
                    "correct_answer": str(trap.correct),
                    "lure_answer": str(trap.lure),
                    "secondary_lure": (
                        str(trap.secondary_lure) if trap.secondary_lure is not None else ""
                    ),
                    "derivation": trap.derivation,
                }
            )
    return {
        "dataset_id": "canonical_traps_v1_pilot",
        "title": "Canonical-answer traps: modified famous problems, three doses",
        "description": (
            "Famous problems with one explicitly modified premise. The lure is the famous "
            "canonical answer (a memorized retrieval target, hence predictable); the correct "
            "answer follows from the modification in one or two certain steps. The three "
            "doses vary only surface similarity to the memorized original."
        ),
        "ground_truth": "hand-derived and reviewed; all answers integers; derivations stored",
        "variants": list(DOSES),
        "n_seeds": len(traps),
        "n_items": len(items),
        "generated_by": "scripts/build_canonical_traps_pilot.py",
        "items": items,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build(TRAPS)
    write_json(cli.destination, data)
    risks: dict[str, int] = {}
    for trap in TRAPS:
        risks[trap.contamination_risk] = risks.get(trap.contamination_risk, 0) + 1
    print(
        f"{cli.destination} | seeds={data['n_seeds']} items={data['n_items']} "
        f"contamination={risks}"
    )

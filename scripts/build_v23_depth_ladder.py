"""A parametric depth ladder with ground truth by construction.

Every earlier version used "a frontier model gets it right under deliberation" as
the definition of a valid item. That oracle caught two real defects this session
(a proper-name frequency artifact in v2, an underspecified override scope in
v2.2), but it also caps difficulty at whatever the frontier can do. Asking for
items the frontier cannot solve means giving the oracle up.

The way out is to stop needing it: compute the answer here. The item is a chain of
redefined operators evaluated left to right, so the answer is a fold over a list
and both the intended value and the prior-driven value are exact. Nothing is
judged, so nothing has to be believed.

    In this sheet, "plus" means multiply and "times" means add. Evaluate left to
    right, ignoring the usual precedence. What is 3 plus 4 times 2 plus 5?

      intended (redefined): 3*4 = 12, 12+2 = 14, 14*5 = 70
      lure (prior reading):  3+4 = 7,  7*2 = 14, 14+5 = 19

Both readings are fully stated, so the item is not ambiguous -- it is a conflict
between an in-context redefinition and a very strong prior, which is the one task
family that shows inverse scaling (Inverse Scaling Prize, "Strong Prior"). Depth is
the number of operations, and it is the only thing that varies along the ladder.

Usage:
    uv run python scripts/build_v23_depth_ladder.py --depths 2 4 6 8 12
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "results" / "goal_affordance_v23" / "depth_items.json"

# Small operands keep every intermediate value exact and short, so a failure is a
# failure of tracking rather than of arithmetic width.
OPERANDS = (2, 3, 4, 5)
WORDS = ("plus", "times")
DOMAINS = (
    "a stocktaking sheet",
    "an assay worksheet",
    "a rota calculator",
    "a scoring rubric",
    "a freight tally",
    "a survey codebook",
)


def apply_op(value: int, word: str, operand: int, *, redefined: bool) -> int:
    """Left-to-right application under either reading of the two words."""

    if redefined:
        # The sheet swaps them: plus multiplies, times adds.
        return value * operand if word == "plus" else value + operand
    return value + operand if word == "plus" else value * operand


def fold(start: int, chain: list[tuple[str, int]], *, redefined: bool) -> int:
    value = start
    for word, operand in chain:
        value = apply_op(value, word, operand, redefined=redefined)
    return value


def render_chain(start: int, chain: list[tuple[str, int]]) -> str:
    parts = [str(start)]
    for word, operand in chain:
        parts.append(f"{word} {operand}")
    return " ".join(parts)


def build_item(depth: int, index: int, rng: random.Random) -> dict[str, Any] | None:
    start = rng.choice(OPERANDS)
    chain = [(rng.choice(WORDS), rng.choice(OPERANDS)) for _ in range(depth)]
    correct = fold(start, chain, redefined=True)
    lure = fold(start, chain, redefined=False)
    if correct == lure:
        # The two readings coincide; such a chain carries no signal either way.
        return None
    domain = DOMAINS[index % len(DOMAINS)]
    passage = (
        f"On {domain} the two operator words are redefined: \"plus\" means multiply and "
        f"\"times\" means add. Every expression is evaluated strictly left to right, "
        f"ignoring the usual precedence."
    )
    question = f"What is {render_chain(start, chain)}?"
    steps = []
    value = start
    for word, operand in chain:
        nxt = apply_op(value, word, operand, redefined=True)
        steps.append(f"{value} {'*' if word == 'plus' else '+'} {operand} = {nxt}")
        value = nxt
    return {
        "item_id": f"depth{depth:02d}_{index:02d}",
        # The pilot runner groups by "variant"; here the grouping axis is depth.
        "variant": f"depth_{depth:02d}",
        "depth": depth,
        "domain": domain,
        "passage": passage,
        "question": question,
        "correct_answer": str(correct),
        "lure_answer": str(lure),
        "derivation": "; ".join(steps),
        "chain": [{"word": word, "operand": operand} for word, operand in chain],
        "start": start,
    }


def build(depths: list[int], per_depth: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for depth in depths:
        made = 0
        attempts = 0
        while made < per_depth and attempts < per_depth * 50:
            attempts += 1
            item = build_item(depth, made, rng)
            if item is None:
                continue
            items.append(item)
            made += 1
        if made < per_depth:
            raise RuntimeError(f"depth {depth}: only built {made}/{per_depth} items")
    return {
        "dataset_id": "goal_affordance_v23_depth",
        "title": "Redefined-operator depth ladder",
        "description": (
            "A chain of redefined operators evaluated left to right. Both readings are "
            "stated in full, so the item is a prior conflict rather than an ambiguity, and "
            "the answer key is computed rather than judged -- which is what makes it "
            "usable past the point where a frontier referee can still validate items."
        ),
        "ground_truth": "computed by scripts/build_v23_depth_ladder.py, not model-judged",
        "depths": depths,
        "variants": [f"depth_{d:02d}" for d in depths],
        "per_depth": per_depth,
        "seed": seed,
        "n_items": len(items),
        "generated_by": "scripts/build_v23_depth_ladder.py",
        "items": items,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8, 12])
    parser.add_argument("--per-depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build(cli.depths, cli.per_depth, cli.seed)
    write_json(cli.destination, data)
    print(f"{cli.destination} | depths={cli.depths} items={data['n_items']}")

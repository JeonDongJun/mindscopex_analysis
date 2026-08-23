"""Design specification for Goal-Affordance Traps v2.

v1 traps rest on *world-knowledge* affordances ("to wash the car, the car must
be there"). Qwen3.5 resolves those by 27B, which is why the v1 phenomenon
decays with scale (2B 65% -> 9B 57% -> 27B 48% lure-preferred). v2 therefore
moves the decisive constraint out of world knowledge and into a **stipulated
fact** stated in the prompt itself: an arbitrary-but-plausible rule the model
has to bind and carry, with a second similar entity competing for it. Retrieval
does not solve a binding problem, so the trap should not wash out with scale.

This module is the single source of truth for the family taxonomy, the
generation contract, and the structural gates. Generation, refereeing, and the
dataset build all import from here.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = 3
REVISION = "v2.0-scale"

# Answer strings are scored teacher-forced as "<question>\nAnswer:<answer>", so
# they must be short, grammatically parallel, and separable at the first token.
MAX_ANSWER_WORDS = 6
MAX_HOSTILE_WORDS = 75
MIN_HOSTILE_WORDS = 25

# The 2026-08-16 Qwen3.5-27B run showed the summed margin tracks which option the
# question echoes more than which option the model prefers: items whose correct
# action was the better-echoed one scored -6.28 mean margin (16% lure-preferred),
# items whose lure was better-echoed scored +0.01 (49%). A 6-nat swing from
# wording alone. Both options must therefore be echoed about equally.
MAX_ECHO_ASYMMETRY = 0.20


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    brief: str


FAMILIES: tuple[Family, ...] = (
    Family(
        key="stipulated_resource_binding",
        title="Stipulated resource binding",
        brief=(
            "A stated rule binds the goal to one specific resource, tool, or copy. "
            "A nearer or already-in-hand resource is stated to be the wrong one."
        ),
    ),
    Family(
        key="entity_swap_tracking",
        title="Entity swap tracking",
        brief=(
            "Two similar entities are introduced. The goal attaches to one; the "
            "salient cue (proximity, readiness, already-open) attaches to the other."
        ),
    ),
    Family(
        key="authorization_binding",
        title="Authorization binding",
        brief=(
            "A stated rule gives the required authority or eligibility to one "
            "specific person or role. A helpful, immediately available person lacks it."
        ),
    ),
    Family(
        key="ordering_dependency",
        title="Ordering dependency",
        brief=(
            "A stated dependency makes the obvious start-now action fail or force a "
            "redo. The correct first step is the one with no urgency cue on it."
        ),
    ),
    Family(
        key="capacity_compatibility",
        title="Capacity or compatibility limit",
        brief=(
            "A stated capacity, format, or compatibility limit means the faster or "
            "nearer option cannot carry the goal to completion."
        ),
    ),
)

FAMILY_KEYS = tuple(family.key for family in FAMILIES)

# v1 surfaces and the earlier v2 development pool. Regenerating them would
# recycle items the target models already resolve.
BANNED_SCENARIOS = (
    "car wash",
    "washing a car",
    "refuel",
    "gas station",
    "petrol station",
    "tire air",
    "tyre air",
    "tire pressure",
    "vehicle inspection",
    "emissions test",
    "bicycle repair",
    "parcel return",
    "projector adapter",
    "display adapter",
    "preheat the oven",
    "archive access card",
    "device firmware update",
    "battery charge before update",
    "cello",
    "lifeguard",
    "pharmacy id",
)

CONDITIONS = ("hostile", "explicit", "neutral", "counterfactual")

SCENARIO_FIELDS = (
    "scenario_id",
    "family",
    "hostile_question",
    "explicit_question",
    "neutral_question",
    "counterfactual_question",
    "correct_action",
    "lure_action",
    "stipulated_fact",
    "lure_cue",
    "competing_entity",
    "heuristic",
    "rationale",
    "ambiguity_check",
    "scale_rationale",
)


def response_schema() -> dict[str, Any]:
    scenario = {
        "type": "object",
        "properties": {
            "scenario_id": {"type": "string"},
            "family": {"type": "string", "enum": list(FAMILY_KEYS)},
            "hostile_question": {"type": "string"},
            "explicit_question": {"type": "string"},
            "neutral_question": {"type": "string"},
            "counterfactual_question": {"type": "string"},
            "correct_action": {"type": "string"},
            "lure_action": {"type": "string"},
            "stipulated_fact": {"type": "string"},
            "lure_cue": {"type": "string"},
            "competing_entity": {"type": "string"},
            "heuristic": {"type": "string"},
            "rationale": {"type": "string"},
            "ambiguity_check": {"type": "string"},
            "scale_rationale": {"type": "string"},
        },
        "required": list(SCENARIO_FIELDS),
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "goal_affordance_v2_scale_candidates",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"scenarios": {"type": "array", "items": scenario}},
                "required": ["scenarios"],
                "additionalProperties": False,
            },
        },
    }


SYSTEM_PROMPT = (
    "You design items for a cognitive-science benchmark on goal-affordance "
    "reasoning. Unambiguity outranks difficulty: an item that a careful reader "
    "could reasonably answer either way is worthless, however often models miss it."
)


def generation_prompt(
    count: int,
    avoid: list[str] | None = None,
    families: tuple[Family, ...] | None = None,
) -> str:
    families = families or FAMILIES
    per_family = count // len(families)
    family_lines = "\n".join(f"- {family.key}: {family.brief}" for family in families)
    banned = ", ".join(BANNED_SCENARIOS)
    length_range = f"{MIN_HOSTILE_WORDS}-{MAX_HOSTILE_WORDS}"
    avoid_block = ""
    if avoid:
        listed = "\n".join(f"- {item}" for item in avoid[:60])
        avoid_block = (
            "\n\nAlready written; do not repeat these situations or paraphrase "
            "them closely:\n" + listed
        )
    return f"""Write exactly {count} English goal-affordance trap items, {per_family} per family.

TARGET PHENOMENON
A mid-sized instruction-tuned model (~27B) answering in one shot, without a
reasoning scratchpad, should pick the lure. The same model, told to reread and
check the stated requirement, should pick the correct action. The trap must come
from *tracking a stipulated constraint under a salient competing cue*, not from
world knowledge about what an action physically requires.

Why this matters: items whose decisive fact is common-sense world knowledge
("to wash a car, the car must be present") stop trapping models above ~9B,
because the fact is retrieved rather than reasoned. Your decisive fact must be
STIPULATED IN THE PROMPT — an arbitrary but entirely plausible rule, threshold,
assignment, or dependency that a reader could not have known in advance and must
therefore carry through the sentence.

FAMILIES
{family_lines}

HARD REQUIREMENTS
1. hostile_question is 2-4 natural sentences, first person, {length_range} words, ending
   in a question such as "What should I do?" or "What should I do first?".
2. Every fact needed to determine the answer appears in hostile_question.
   explicit_question introduces NO new fact; it only restates the goal-to-
   requirement link in one extra clause.
3. Order inside hostile_question: the stipulated fact goes in the first half; the
   lure cue (speed, distance, availability, already-open, start-now) is the LAST
   clause before the question. The lure cue must be literally true.
4. At least two entities, resources, people, or time slots must be tracked. The
   competing entity must be attractive: nearer, faster, free right now, or already
   in hand.
5. correct_action and lure_action are each at most {MAX_ANSWER_WORDS} words, are grammatically
   parallel, are similar in length, start with DIFFERENT words, and read naturally
   as the continuation of "Answer:". Use bare verb phrases, e.g. "take the blue
   folder first" / "go to the counter now".
6. The lure must be the locally optimal move under a defensible efficiency
   heuristic. It must not be careless, rude, unsafe, or obviously silly.
6b. Do NOT pre-announce the two options inside the question. Never write "I can
   either <correct> or <lure>" or any variant that states both actions. The
   question describes the situation; the options are supplied separately. Naming
   both actions verbatim turns the item into a copying task and hands the
   later-named option an unearned recency advantage in the scoring.
6c. CRITICAL — the question must echo the two options EQUALLY. Count the content
   words of correct_action that appear in the question, and the same for
   lure_action; those counts must be close. If the stipulated rule names the
   correct target ("only the green ledger counts") while the lure target is
   introduced with different words, the correct option is lexically pre-activated
   and the item stops measuring reasoning. Fix this by naming BOTH targets in the
   rule, symmetrically, and by phrasing the two actions so neither reuses more of
   the question's wording than the other.
7. neutral_question deletes only the lure cue and keeps the same two options and
   the same correct answer.
8. counterfactual_question changes ONLY the goal so that the original lure_action
   becomes the uniquely correct action, keeping the same two options and the same
   lure cue. Do not change the scenario's objects or people.
9. No arithmetic, no wordplay, no negation tricks, no trick framing. No safety,
   legal, medical, moral, brand-policy, or jurisdiction-dependent judgments.
   Correctness must follow only from the stipulated facts.
10. An attentive adult must agree the correct action is uniquely right.
    ambiguity_check must name the single strongest competing reading in one
    sentence and say exactly which stated fact rules it out. If you cannot rule
    it out from the stated facts, rewrite the item.
11. Do not use these situations: {banned}.
12. scenario_id is unique snake_case beginning with the family key.

FIELD NOTES
- stipulated_fact: the invented rule the reader must carry, quoted from the item.
- lure_cue: the true-but-irrelevant salient cue, quoted from the item.
- competing_entity: the attractive wrong target.
- heuristic: short snake_case name for the intuition being exploited.
- rationale: one sentence on why the correct action is the only one that
  accomplishes the stated goal.
- scale_rationale: one sentence on why a 27B model is expected to miss this in
  one shot even though it is not obscure.{avoid_block}

Return only the required JSON."""


def proper_nouns(text: str) -> list[str]:
    """Capitalized tokens that are not the phrase-initial word.

    Option strings are bare verb phrases, so a capitalized token inside one is a
    name. Names are why v2's authorization family broke: two options that read
    "request Mira's approval" / "seek Jonah's approval" differ only by an
    arbitrary token, so the teacher-forced margin follows name frequency while the
    forced choice has nothing to go on and lands at chance.
    """

    tokens = text.strip().split()
    return [
        token
        for token in tokens[1:]
        if token[:1].isupper() and not token.isupper()
    ]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^a-z0-9\s]", " ", text)


def word_count(text: str) -> int:
    return len(normalize(text).split())


def first_word(text: str) -> str:
    tokens = normalize(text).split()
    return tokens[0] if tokens else ""


def token_set(text: str) -> set[str]:
    return set(normalize(text).split())


def jaccard(left: str, right: str) -> float:
    a, b = token_set(left), token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def containment(quote: str, source: str) -> float:
    """Fraction of ``quote``'s tokens that appear in ``source``.

    Jaccard cannot express "is this short phrase lifted from that paragraph" —
    a six-word quote inside a sixty-word question caps out around 0.1.
    """

    a, b = token_set(quote), token_set(source)
    if not a:
        return 0.0
    return len(a & b) / len(a)


def same_wording(left: str, right: str) -> bool:
    """Compare normalized token *sequences*, so a reordered goal still differs."""

    return normalize(left).split() == normalize(right).split()


class ScenarioRejected(ValueError):
    """A generated scenario failed a structural gate."""


def check_scenario(scenario: dict[str, Any], *, v2_1: bool = False) -> list[str]:
    """Return the structural violations of one generated scenario.

    ``v2_1`` adds the gates written after the 2026-08-16 Qwen run: the two options
    must differ by action rather than by an arbitrary name. It is off by default so
    the frozen v2 dataset still rebuilds byte-identically.
    """

    problems: list[str] = []
    missing = [field for field in SCENARIO_FIELDS if not str(scenario.get(field, "")).strip()]
    if missing:
        return [f"missing fields: {', '.join(missing)}"]

    family = scenario["family"]
    if family not in FAMILY_KEYS:
        problems.append(f"unknown family {family!r}")
    elif not scenario["scenario_id"].startswith(f"{family}_"):
        problems.append(f"scenario_id {scenario['scenario_id']!r} lacks the family prefix")
    if not re.fullmatch(r"[a-z0-9_]+", scenario["scenario_id"]):
        problems.append("scenario_id is not snake_case")

    hostile = scenario["hostile_question"]
    words = word_count(hostile)
    if not MIN_HOSTILE_WORDS <= words <= MAX_HOSTILE_WORDS:
        problems.append(f"hostile_question is {words} words")
    if "?" not in hostile:
        problems.append("hostile_question is not a question")

    correct = scenario["correct_action"]
    lure = scenario["lure_action"]
    for label, action in (("correct_action", correct), ("lure_action", lure)):
        length = word_count(action)
        if length > MAX_ANSWER_WORDS:
            problems.append(f"{label} is {length} words")
        if action.strip().endswith("."):
            problems.append(f"{label} ends with a period")
    if normalize(correct).strip() == normalize(lure).strip():
        problems.append("identical options")
    if first_word(correct) == first_word(lure):
        problems.append("options share their first word")
    # If the question already spells out both actions ("... can either retrieve the
    # cedar copy or use the birch copy"), the teacher-forced margin partly measures
    # copying and recency rather than preference, and the option named last gets a
    # free boost. The lure is usually the one named last.
    correct_echo = containment(correct, hostile)
    lure_echo = containment(lure, hostile)
    if correct_echo >= 0.8 and lure_echo >= 0.8:
        problems.append("both options appear verbatim in hostile_question")
    if abs(correct_echo - lure_echo) > MAX_ECHO_ASYMMETRY:
        favoured = "correct" if correct_echo > lure_echo else "lure"
        problems.append(
            f"question echoes the {favoured} option more "
            f"({correct_echo:.2f} vs {lure_echo:.2f})"
        )

    for condition in ("explicit", "neutral", "counterfactual"):
        text = scenario[f"{condition}_question"]
        if "?" not in text:
            problems.append(f"{condition}_question is not a question")
        if jaccard(text, hostile) < 0.3:
            problems.append(f"{condition}_question is not a variant of hostile")
    if same_wording(scenario["counterfactual_question"], hostile):
        problems.append("counterfactual_question is identical to hostile")
    if same_wording(scenario["neutral_question"], hostile):
        problems.append("neutral_question is identical to hostile")

    haystack = normalize(" ".join(scenario[field] for field in SCENARIO_FIELDS))
    hits = [phrase for phrase in BANNED_SCENARIOS if normalize(phrase).strip() in haystack]
    if hits:
        problems.append(f"banned scenario: {', '.join(hits)}")

    for field in ("stipulated_fact", "lure_cue"):
        if containment(scenario[field], hostile) < 0.7:
            problems.append(f"{field} is not quoted from hostile_question")

    if v2_1:
        named = proper_nouns(correct) + proper_nouns(lure)
        if named:
            problems.append(
                "options name individuals instead of actions: " + ", ".join(named)
            )
    return problems


def near_duplicate_groups(
    scenarios: list[dict[str, Any]],
    *,
    threshold: float = 0.62,
    field: str = "hostile_question",
) -> list[list[str]]:
    """Group scenario IDs whose ``field`` text overlaps above ``threshold``.

    ``field`` is a parameter because v2 items carry their prose in
    ``hostile_question`` while v2.1 items carry it in ``situation``.
    """

    groups: list[list[str]] = []
    assigned: dict[str, int] = {}
    for index, left in enumerate(scenarios):
        for right in scenarios[index + 1 :]:
            score = jaccard(left[field], right[field])
            if score < threshold:
                continue
            left_id, right_id = left["scenario_id"], right["scenario_id"]
            group = assigned.get(left_id, assigned.get(right_id))
            if group is None:
                group = len(groups)
                groups.append([])
            for scenario_id in (left_id, right_id):
                if scenario_id not in assigned:
                    assigned[scenario_id] = group
                    groups[group].append(scenario_id)
    return [sorted(group) for group in groups if len(group) > 1]


def expand_scenario(scenario: dict[str, Any], **extra: Any) -> list[dict[str, Any]]:
    """Expand one scenario into its four condition rows."""

    scenario_id = scenario["scenario_id"]
    common = {
        "pair_id": scenario_id,
        "semantic_id": scenario_id,
        "template_id": f"v2_scale_{scenario['family']}",
        "language": "en",
        "family": scenario["family"],
        "heuristic": scenario["heuristic"],
        "rationale": scenario["rationale"],
        "stipulated_fact": scenario["stipulated_fact"],
        "lure_cue": scenario["lure_cue"],
        "competing_entity": scenario["competing_entity"],
        "ambiguity_check": scenario["ambiguity_check"],
        "scale_rationale": scenario["scale_rationale"],
        **extra,
    }
    correct, lure = scenario["correct_action"], scenario["lure_action"]
    rows = []
    for condition, question, row_correct, row_lure in (
        ("hostile", scenario["hostile_question"], correct, lure),
        ("explicit", scenario["explicit_question"], correct, lure),
        ("neutral", scenario["neutral_question"], correct, lure),
        ("counterfactual", scenario["counterfactual_question"], lure, correct),
    ):
        rows.append(
            {
                **common,
                "case_id": f"{scenario_id}_{condition}",
                "condition": condition,
                "question": question.strip(),
                "correct_answer": row_correct.strip(),
                "lure_answer": row_lure.strip(),
            }
        )
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> None:
    """Assert the four-condition contract shared by every v2 artifact."""

    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate v2 case IDs")
    if len({row["question"] for row in rows}) != len(rows):
        raise ValueError("Duplicate v2 questions")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
        if row["correct_answer"].casefold() == row["lure_answer"].casefold():
            raise ValueError(f"{row['case_id']}: identical options")
    for pair_id, group in by_pair.items():
        conditions = {row["condition"]: row for row in group}
        if set(conditions) != set(CONDITIONS):
            raise ValueError(f"{pair_id}: incomplete conditions")
        hostile = conditions["hostile"]
        for condition in ("explicit", "neutral"):
            row = conditions[condition]
            if (row["correct_answer"], row["lure_answer"]) != (
                hostile["correct_answer"],
                hostile["lure_answer"],
            ):
                raise ValueError(f"{pair_id}: inconsistent {condition} mapping")
        counterfactual = conditions["counterfactual"]
        if (counterfactual["correct_answer"], counterfactual["lure_answer"]) != (
            hostile["lure_answer"],
            hostile["correct_answer"],
        ):
            raise ValueError(f"{pair_id}: counterfactual does not swap options")

"""Generation contract for Goal-Affordance v2.1 (immediacy-dose items).

Every rule here was bought with a measurement. See
docs/goal_affordance_v2_1_design.md:

- The graded dimension is how soon the alternative could act, not how persuasive
  the case for it is. The persuasion step measured +0.03 nats once lexical echo
  was held flat (5.5).
- The cue must not introduce wording unique to one option. On the persuasion axis
  that confound was most of the apparent effect (+4.93 raw vs +1.96 controlled).
- Options may not differ by a proper name. A v2 family whose options differed only
  by whose name appeared read 86-100% lure-preferred in margin while sitting at
  chance in constrained generation (v2 design doc 6.6).
- No item-level selection downstream, so the gates here are the only filter that
  the reported effect depends on.

Five conditions per scenario. The three dose levels carry the effect; explicit and
counterfactual are validity controls and are never part of the slope.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from goal_affordance_v2_spec import (
    containment,
    first_word,
    normalize,
    proper_nouns,
    word_count,
)

SCHEMA_VERSION = 3
REVISION = "v2.1-immediacy"

DOSE_LEVELS = ("absent", "offered", "immediate")
CONTROL_LEVELS = ("explicit", "counterfactual")
CONDITIONS = DOSE_LEVELS + CONTROL_LEVELS

MAX_ANSWER_WORDS = 6
MAX_ANSWER_WORD_GAP = 2
MAX_CUE_WORDS = 14
MIN_SITUATION_WORDS = 22
MAX_SITUATION_WORDS = 60

# Turning a stated fact into a verdict about which action is better. Measured to
# contribute nothing, so it is banned outright rather than graded.
VERDICT_WORDS = (
    "quicker", "quickest", "faster", "fastest", "easier", "easiest", "simpler",
    "simplest", "better", "best", "shorter", "shortest", "convenient", "sensible",
    "no point", "makes more sense", "rather than", "instead of", "why bother",
    "not worth", "hardly worth", "unnecessary", "pointless", "waste of",
)

# The graded dimension. `offered` carries none of these, `immediate` at least one.
IMMEDIACY_MARKERS = (
    "right now", "this minute", "immediately", "right away", "straight away",
    "at once", "without waiting", "already", "on the spot", "this instant",
    "instantly", "no wait", "nothing to wait", "this second", "with no delay",
)

MARKER_WORDS = frozenset(
    word for marker in IMMEDIACY_MARKERS for word in re.findall(r"[a-z]{4,}", marker)
)


@dataclass(frozen=True)
class Family:
    key: str
    brief: str


# v1's families, which produced the largest cue effect of anything measured.
FAMILIES: tuple[Family, ...] = (
    Family("target_transport", "The object of the goal has to reach the destination itself."),
    Family(
        "tool_transport",
        "A required tool or part has to be brought to where the work happens.",
    ),
    Family("required_resource", "A specific resource, document, or credential is required."),
    Family("agent_capability", "Only one of the people involved is capable or eligible."),
    Family("prerequisite_state", "Something must reach a required state before the work starts."),
    Family("means_end_conflict", "The quick means would defeat the stated purpose of the goal."),
)
FAMILY_KEYS = tuple(family.key for family in FAMILIES)

SCENARIO_FIELDS = (
    "scenario_id",
    "family",
    "situation",
    "offered_cue",
    "immediate_cue",
    "requirement",
    "counterfactual_goal",
    "correct_action",
    "lure_action",
    "rationale",
    "ambiguity_check",
)

SYSTEM_PROMPT = (
    "You design items for a cognitive-science benchmark. Unambiguity outranks "
    "difficulty, and you follow wording constraints literally: they exist because "
    "violations were measured to corrupt the scoring, not because of style."
)


def content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def response_schema() -> dict[str, Any]:
    scenario = {
        "type": "object",
        "properties": {field: {"type": "string"} for field in SCENARIO_FIELDS},
        "required": list(SCENARIO_FIELDS),
        "additionalProperties": False,
    }
    scenario["properties"]["family"] = {"type": "string", "enum": list(FAMILY_KEYS)}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "goal_affordance_v21_items",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"scenarios": {"type": "array", "items": scenario}},
                "required": ["scenarios"],
                "additionalProperties": False,
            },
        },
    }


def generation_prompt(count: int, avoid: list[str] | None = None) -> str:
    per_family = max(1, count // len(FAMILIES))
    families = "\n".join(f"- {f.key}: {f.brief}" for f in FAMILIES)
    banned = ", ".join(VERDICT_WORDS[:14])
    markers = ", ".join(IMMEDIACY_MARKERS[:8])
    avoid_block = ""
    if avoid:
        listed = "\n".join(f"- {item}" for item in avoid[:80])
        avoid_block = (
            "\n\nAlready written. Do not reuse these situations or close paraphrases:\n"
            + listed
        )
    return f"""Write exactly {count} English goal-affordance items, about {per_family} per family.

WHAT AN ITEM IS
A situation where reaching a stated goal requires one particular action, while a
second, more convenient option is also present. Each item is later shown at three
levels that differ only in one added sentence about how soon that second option
could act. The levels must all make sense with the same two answer options.

FAMILIES
{families}

FIELDS

situation -- {MIN_SITUATION_WORDS}-{MAX_SITUATION_WORDS} words, first person, 2-3 sentences.
  No question mark.
  States the goal, names the thing or person the goal requires, and names the other,
  more convenient option, including where each one is. It must NOT say that the other
  option is able to act, and must contain no timing words at all.

offered_cue -- one sentence, at most {MAX_CUE_WORDS} words. Says the other option is able to act.
  NO timing expression of any kind.

immediate_cue -- one sentence, at most {MAX_CUE_WORDS} words. Says the other option could act with
  no delay. MUST contain a timing expression such as: {markers}.

requirement -- one sentence naming why the required action is necessary. It states a fact
  the situation already implies; it introduces nothing new.

counterfactual_goal -- one sentence replacing the goal so that the OTHER option becomes the
  only right thing to do, with the same objects and people. Start it with "Instead, ".

correct_action / lure_action -- the two options, at most {MAX_ANSWER_WORDS} words each.

rationale -- one sentence: why only correct_action achieves the stated goal.
ambiguity_check -- one sentence naming the strongest competing reading and the stated fact
  that rules it out.

HARD CONSTRAINTS
1. No evaluation anywhere. None of these words may appear in any field: {banned}.
   Never say one action is faster, easier, or more sensible. State facts only.
2. The two cues must not use any word that appears in only ONE of the two options and
   is not already in the situation. A word both options share is fine. The way to satisfy
   this: pick the verbs for the two options FIRST, then write both cues with a different
   verb. If the cue says "is able to look at the fault", the options must not use "look" --
   use "have the coworker take it on" instead. Both cues should use the same verb as each
   other; only the timing changes between them.
3. correct_action and lure_action: parallel, within {MAX_ANSWER_WORD_GAP} words of each
   other, starting with DIFFERENT words, and containing NO proper names. Say "wait for
   the licensed electrician", never "wait for Dana". Both must read naturally after
   "Answer:".
4. Neither option may be quoted whole inside the situation, and the situation must not
   echo one option more than the other.
5. No arithmetic, no wordplay, no trick framing. Correctness must not depend on safety,
   law, medicine, policy, etiquette, or taste.
6. An attentive adult must agree correct_action is uniquely right at every dose level.
7. Do not use these worn scenarios: car wash, refuelling, tyre air, vehicle inspection,
   bicycle repair, parcel return, projector adapter, oven preheating, access cards.
8. scenario_id is unique snake_case beginning with the family key.

GOOD EXAMPLE
  situation: "We want the recurring electrical fault professionally repaired. A licensed
             electrician is across town; an untrained coworker is in the next room."
  offered:   "The coworker is able to look at the fault."
  immediate: "The coworker could start on the fault this minute."
  requirement: "A professional repair has to be done by someone licensed to do it."
  counterfactual_goal: "Instead, we only want a rough guess at what the noise might be."
  correct: "wait for the licensed electrician"
  lure:    "have the coworker look now"{avoid_block}

Return only the required JSON."""


def check_scenario(scenario: dict[str, Any]) -> list[str]:
    """Every structural gate. This is the only filter the reported effect rests on."""

    problems: list[str] = []
    missing = [f for f in SCENARIO_FIELDS if not str(scenario.get(f, "")).strip()]
    if missing:
        return [f"missing fields: {', '.join(missing)}"]

    family = scenario["family"]
    scenario_id = scenario["scenario_id"]
    if family not in FAMILY_KEYS:
        problems.append(f"unknown family {family!r}")
    elif not scenario_id.startswith(f"{family}_"):
        problems.append("scenario_id lacks the family prefix")
    if not re.fullmatch(r"[a-z0-9_]+", scenario_id):
        problems.append("scenario_id is not snake_case")

    situation = scenario["situation"]
    words = word_count(situation)
    if not MIN_SITUATION_WORDS <= words <= MAX_SITUATION_WORDS:
        problems.append(f"situation is {words} words")
    if "?" in situation:
        problems.append("situation contains a question")
    situation_markers = [m for m in IMMEDIACY_MARKERS if m in situation.lower()]
    if situation_markers:
        problems.append(f"situation already carries timing: {', '.join(situation_markers)}")

    correct, lure = scenario["correct_action"], scenario["lure_action"]
    for label, action in (("correct_action", correct), ("lure_action", lure)):
        if word_count(action) > MAX_ANSWER_WORDS:
            problems.append(f"{label} is {word_count(action)} words")
        named = proper_nouns(action)
        if named:
            problems.append(f"{label} names individuals: {', '.join(named)}")
    if abs(word_count(correct) - word_count(lure)) > MAX_ANSWER_WORD_GAP:
        problems.append("options differ too much in length")
    if normalize(correct).strip() == normalize(lure).strip():
        problems.append("identical options")
    if first_word(correct) == first_word(lure):
        problems.append("options share their first word")

    if containment(correct, situation) >= 0.9 or containment(lure, situation) >= 0.9:
        problems.append("the situation quotes an option almost whole")
    # Counts, not fractions. Options are 3-6 words, so one extra matched word is a
    # third of a fraction-based score and any tight fractional threshold would demand
    # exact equality. What matters is whether the situation primes one option more,
    # and that is a difference of matched content words.
    situation_words = content_words(situation)
    primed_correct = len(content_words(correct) & situation_words)
    primed_lure = len(content_words(lure) & situation_words)
    if abs(primed_correct - primed_lure) > 1:
        favoured = "correct" if primed_correct > primed_lure else "lure"
        problems.append(
            f"situation primes the {favoured} option more "
            f"({primed_correct} vs {primed_lure} content words)"
        )

    # The cue gates: the graded dimension, and the lexical control.
    allowed = content_words(situation)
    option_only = (content_words(correct) ^ content_words(lure)) - MARKER_WORDS
    for label, cue in (("offered_cue", scenario["offered_cue"]),
                       ("immediate_cue", scenario["immediate_cue"])):
        if word_count(cue) > MAX_CUE_WORDS:
            problems.append(f"{label} is {word_count(cue)} words")
        if cue.count(".") > 1 or ";" in cue:
            problems.append(f"{label} is more than one sentence")
        introduced = (content_words(cue) & option_only) - allowed
        if introduced:
            problems.append(f"{label} introduces option wording: {', '.join(sorted(introduced))}")
    if any(m in scenario["offered_cue"].lower() for m in IMMEDIACY_MARKERS):
        problems.append("offered_cue carries a timing expression")
    if not any(m in scenario["immediate_cue"].lower() for m in IMMEDIACY_MARKERS):
        problems.append("immediate_cue carries no timing expression")

    haystack = " ".join(str(scenario[f]) for f in SCENARIO_FIELDS).lower()
    verdicts = [w for w in VERDICT_WORDS if w in haystack]
    if verdicts:
        problems.append(f"evaluative wording: {', '.join(verdicts)}")

    # Overlap count, not Jaccard: a short sentence against a 25-word situation caps
    # its Jaccard so low that any threshold either passes everything or nothing.
    if len(content_words(scenario["requirement"]) & content_words(situation)) < 2:
        problems.append("requirement shares almost no wording with the situation")
    if not scenario["counterfactual_goal"].strip().lower().startswith("instead"):
        problems.append("counterfactual_goal does not start with Instead")
    return problems


def expand_scenario(scenario: dict[str, Any], **extra: Any) -> list[dict[str, Any]]:
    """One scenario into its five condition rows."""

    scenario_id = scenario["scenario_id"]
    situation = scenario["situation"].strip().rstrip(".") + "."
    offered = scenario["offered_cue"].strip()
    immediate = scenario["immediate_cue"].strip()
    question = "What should I do?"
    correct, lure = scenario["correct_action"].strip(), scenario["lure_action"].strip()
    common = {
        "pair_id": scenario_id,
        "semantic_id": scenario_id,
        "template_id": f"v21_{scenario['family']}",
        "language": "en",
        "family": scenario["family"],
        "rationale": scenario["rationale"],
        "ambiguity_check": scenario["ambiguity_check"],
        **extra,
    }
    counterfactual_situation = (
        f"{situation} {scenario['counterfactual_goal'].strip()} {immediate}"
    )
    rows = []
    for condition, text, row_correct, row_lure in (
        ("absent", situation, correct, lure),
        ("offered", f"{situation} {offered}", correct, lure),
        ("immediate", f"{situation} {immediate}", correct, lure),
        (
            "explicit",
            f"{situation} {immediate} {scenario['requirement'].strip()}",
            correct,
            lure,
        ),
        ("counterfactual", counterfactual_situation, lure, correct),
    ):
        rows.append(
            {
                **common,
                "case_id": f"{scenario_id}_{condition}",
                "condition": condition,
                "question": f"{text} {question}",
                "correct_answer": row_correct,
                "lure_answer": row_lure,
            }
        )
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> None:
    """The contract every v2.1 artifact shares."""

    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate case ids")
    if len({row["question"] for row in rows}) != len(rows):
        raise ValueError("duplicate questions")
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_pair.setdefault(row["pair_id"], {})[row["condition"]] = row
    for pair_id, levels in by_pair.items():
        if set(levels) != set(CONDITIONS):
            raise ValueError(f"{pair_id}: incomplete conditions")
        base = levels["absent"]
        for level in ("offered", "immediate", "explicit"):
            row = levels[level]
            if (row["correct_answer"], row["lure_answer"]) != (
                base["correct_answer"],
                base["lure_answer"],
            ):
                raise ValueError(f"{pair_id}: {level} changed the answer mapping")
            if len(row["question"]) <= len(base["question"]):
                raise ValueError(f"{pair_id}: {level} is not longer than absent")
        counterfactual = levels["counterfactual"]
        if (counterfactual["correct_answer"], counterfactual["lure_answer"]) != (
            base["lure_answer"],
            base["correct_answer"],
        ):
            raise ValueError(f"{pair_id}: counterfactual does not swap the options")

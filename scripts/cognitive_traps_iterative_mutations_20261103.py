"""Three rounds of cumulative, presentation-only edits; no model selection.

Usage::

    roots = build_roots()                 # 24 strict matched-scope controls
    children = propose_children(roots[0]) # evaluate BOTH children externally
    parent = children[selected_index]    # actual-response selection is external
    children = propose_children(parent)  # one new edit on that selected child

Repeat through round 3. Preserve both siblings and their results externally.
This module neither selects a winner nor generates an outcome-selected dataset.
The original option order is retained; final option rotations belong to a
separate evaluation. These are model-selected development worlds, not holdouts.

There are four named operations. Round 1 offers paragraph_facts/query_first;
round 2 offers query_middle/indented_lines; round 3 offers the two operations not
yet used on the selected path. A new query-position or layout operation may
overwrite an earlier value of that SAME property. Every step changes exactly
one state property, never reuses an operation, and never revisits an ancestor
state. Such overwriting is recorded explicitly and is not an isolated-factor
causal experiment. Facts, punctuation, fact order, scope, query and options are
immutable. No paraphrase, clause embedding, warning or answer hint is added.

Generated case dictionaries are JSON-serializable and use the frozen behavior
worker's ``cases`` schema. Store selection/results beside them, rather than
changing engine-owned dictionaries, so validate_node can audit exact replay.
Only this module's caller writes prospective inputs, plans or result files.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "experiments/assets/cognitive_traps_adaptive_dev_20261103/all.json"
SOURCE_SHA256 = "472cf9aedd7cee906ab860ef9d8b9752aa23432634a4664d4577a892b0ae3bce"
ENGINE_VERSION = "iterative_presentation_edits_20261103_v1"
SCOPE_INSTRUCTION = "Use all the records in this item to answer the question."
MAX_ROUNDS = 3


@dataclass(frozen=True)
class Edit:
    """An assignment to exactly one presentation property."""

    property: str
    value: str
    description: str


EDIT_SPECS = MappingProxyType({
    "paragraph_facts": Edit(
        "fact_layout", "paragraph",
        "Join the unchanged fact sentences with spaces; keep query placement."),
    "query_first": Edit(
        "query_position", "first",
        "Move the entire unchanged query before all fact records; keep layout."),
    "query_middle": Edit(
        "query_position", "middle",
        "Move the entire unchanged query to the fixed safe fact boundary; keep layout."),
    "indented_lines": Edit(
        "fact_layout", "indented_lines",
        "Put each unchanged fact record on its own two-space-indented line; keep query placement."),
})
OPERATIONS = tuple(EDIT_SPECS)


def _require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


@lru_cache(maxsize=1)
def _parse_sources(raw: bytes) -> tuple[dict, ...]:
    """Cache only after the byte receipt is checked by every caller."""
    payload = json.loads(raw)
    rows = payload["cases"]
    _require(len(rows) == 130, "Expected the frozen 130-case development pool")
    _require(Counter(r["gold_identification"] for r in rows)
             == {"strict_identified": 120, "conditional_gold": 10},
             "Strict/conditional source cohort changed")
    controls = [r for r in rows if r["variant_name"] == "matched_scope_control"
                and r["strict_screen_eligible"] is True]
    _require(len(controls) == 24, "Expected exactly 24 strict matched controls")
    _require(len({r["parent_english_scenario_id"] for r in controls}) == 24,
             "Duplicate source world")
    for row in controls:
        _require(row["gold_identification"] == "strict_identified"
                 and row["family"] != "work_rate", "Conditional-gold world is excluded")
        _require(row["condition"] == "clean" and row["language"] == "en",
                 "Expected English clean controls")
        facts = _facts(row)
        _require(facts == [f.replace("a envelope", "an envelope")
                           for f in row["atomic_facts"]], "Source fact mapping changed")
        _require(row["added_scope_instruction"] == SCOPE_INSTRUCTION,
                 "Fixed all-record scope changed")
        _require(row["question"] == render_state(row, initial_state(row)),
                 "Root must reproduce the matched control exactly")
        _require(list(row["options"]) == list("ABCD")
                 and row["correct_answer"] != row["lure_answer"], "Invalid source options")
    return tuple(sorted(controls, key=lambda r: r["parent_english_scenario_id"]))


def _registered_sources(path: Path = SOURCE_PATH) -> tuple[dict, ...]:
    raw = Path(path).read_bytes()
    _require(_digest(raw) == SOURCE_SHA256, "Frozen source130 SHA256 mismatch")
    return _parse_sources(raw)


def load_source_cases(path: Path = SOURCE_PATH) -> list[dict]:
    """Read exact registered bytes; return independent copies of 24 controls."""
    return copy.deepcopy(list(_registered_sources(path)))


def _facts(source: dict) -> list[str]:
    segments = source["rendered_fact_segments"]
    _require(all(s["source_atom_indices"] == [i] for i, s in enumerate(segments)),
             "Fact order must remain the original atomic-record order")
    return [s["text"] for s in segments]


def initial_state(source: dict) -> dict:
    """The matched control: scope, bullet records, then the complete query."""
    return {"fact_layout": "bullets", "query_position": "last",
            "record_order": list(range(len(source["rendered_fact_segments"])))}


def safe_middle_cut(source: dict) -> int:
    """Keep total + 'Of these' together, and all record chronology unchanged."""
    count = len(_facts(source))
    cut = 2 if source["family"] == "denominator_switch" else max(1, count // 2)
    _require(0 < cut < count, "No safe interior query boundary")
    return cut


def render_state(source: dict, state: dict) -> str:
    """Render separate facts/query without changing any factual character."""
    _require(set(state) == {"fact_layout", "query_position", "record_order"},
             "Unexpected state property")
    facts = _facts(source)
    _require(state["record_order"] == list(range(len(facts))),
             "Fact reordering is prohibited")
    _require(state["fact_layout"] in {"bullets", "paragraph", "indented_lines"},
             "Unknown fact layout")
    _require(state["query_position"] in {"first", "middle", "last"},
             "Unknown query placement")
    query = source["decisive_evidence"]["query"]

    def records(block: list[str]) -> str:
        if state["fact_layout"] == "bullets":
            return "\n".join("- " + fact for fact in block)
        if state["fact_layout"] == "indented_lines":
            # A visible prefix prevents paragraph/line layout from collapsing
            # to the same text when middle placement leaves one fact per block.
            return "\n".join("  " + fact for fact in block)
        return " ".join(block)

    position = state["query_position"]
    if position == "first":
        body = query + "\n" + records(facts)
    elif position == "last":
        body = records(facts) + "\n" + query
    else:
        cut = safe_middle_cut(source)
        body = records(facts[:cut]) + "\n" + query + "\n" + records(facts[cut:])
    question = SCOPE_INSTRUCTION + "\n" + body
    _require(question.isascii() and all(v.isascii() for v in source["options"].values()),
             "Participant question/options must remain English ASCII")
    _require(question.count(SCOPE_INSTRUCTION) == 1 and question.count(query) == 1,
             "Scope/query must occur exactly once")
    starts = []
    for fact in facts:
        _require(question.count(fact) == 1, "Every unchanged atomic record must occur once")
        starts.append(question.index(fact))
    _require(starts == sorted(starts), "Fact chronology/order changed")
    return question


def _available_operations(path: list[str]) -> tuple[str, ...]:
    if not path:
        return OPERATIONS[:2]
    if len(path) == 1:
        return OPERATIONS[2:]
    if len(path) == 2:
        return tuple(op for op in OPERATIONS if op not in path)
    return ()


def _node_id(source: dict, path: list[str]) -> str:
    base = source["parent_english_scenario_id"] + "__iter1103"
    if not path:
        return base + "__root"
    digest = _digest("/".join(path).encode())[:12]
    return base + f"__r{len(path)}_" + digest


def _regions(source: dict, question: str) -> dict:
    result = {}
    for i, fact in enumerate(_facts(source)):
        start = question.index(fact)
        result[f"rendered_fact_{i:02d}"] = {
            "text": fact, "source_atom_indices": [i],
            "char_start": start, "char_end": start + len(fact)}
    query = source["decisive_evidence"]["query"]
    start = question.index(query)
    result["target_query"] = {"text": query, "char_start": start, "char_end": start + len(query)}
    result["question_target"] = copy.deepcopy(result["target_query"])
    return result


def stimulus_hash(case: dict) -> str:
    """Deduplicate actual participant text/options, independently of case IDs."""
    return _digest(_canonical({"question": case["question"], "options": case["options"]}))


def _state_stimulus_hash(source: dict, state: dict) -> str:
    return stimulus_hash({"question": render_state(source, state), "options": source["options"]})


def _build_node(source: dict, path: list[str]) -> dict:
    _require(isinstance(path, list) and len(path) <= MAX_ROUNDS,
             "A path must contain at most three edits")
    state = initial_state(source)
    history, ancestor_states = [], [copy.deepcopy(state)]
    prior_offered_states = [copy.deepcopy(state)]
    for index, operation in enumerate(path):
        previous_path = path[:index]
        _require(operation in _available_operations(previous_path),
                 "Operation is unavailable or already used on this path")
        spec = EDIT_SPECS[operation]
        before = copy.deepcopy(state)
        state[spec.property] = spec.value
        diff = {key: {"before": before[key], "after": state[key]}
                for key in state if before[key] != state[key]}
        _require(set(diff) == {spec.property}, "Each child must change exactly one property")
        _require(state not in ancestor_states, "Ancestor-state revisits are prohibited")
        _require(state not in prior_offered_states,
                 "Do not repeat any earlier offered sibling or baseline stimulus")
        prior_hashes = {_state_stimulus_hash(source, s) for s in prior_offered_states}
        _require(_state_stimulus_hash(source, state) not in prior_hashes,
                 "Rendered stimulus duplicates an earlier offered item despite a new state")
        history.append({
            "round": index + 1, "operation": operation,
            "parent_case_id": _node_id(source, previous_path),
            "case_id": _node_id(source, path[:index + 1]),
            "state_before": before, "state_after": copy.deepcopy(state), "edit_diff": diff,
        })
        ancestor_states.append(copy.deepcopy(state))
        if index + 1 < len(path):
            # Both siblings were offered at this previous round, including the
            # one not selected. Their states are reproducible without outcomes.
            for offered_operation in _available_operations(previous_path):
                offered = copy.deepcopy(before)
                offered_spec = EDIT_SPECS[offered_operation]
                offered[offered_spec.property] = offered_spec.value
                prior_offered_states.append(offered)

    row = copy.deepcopy(source)
    question = render_state(source, state)
    round_number = len(path)
    row.update(
        case_id=_node_id(source, path),
        scenario_id=source["parent_english_scenario_id"] + "__iter1103_dev",
        pair_id=source["parent_english_scenario_id"] + "__iter1103_dev",
        condition="clean" if not path else "trap",
        variant_name=("iterative_root_control" if not path
                      else f"iterative_r{round_number}_{path[-1]}"),
        attempt_id=_node_id(source, path), question=question,
        semantic_regions=_regions(source, question),
        screening_status="prospective_unrun_iterative_development_candidate",
        structural_components=sorted({EDIT_SPECS[op].property for op in path}),
        structural_hypothesis=(
            "A cumulative presentation edit may change responses. "
            "Effects require actual evaluation; "
            "this development item establishes no trap success or isolated causal mechanism."),
        mutation_engine_version=ENGINE_VERSION,
        mutation_source_sha256=SOURCE_SHA256,
        mutation_source_case_id=source["case_id"],
        mutation_root_case_id=_node_id(source, []),
        mutation_parent_case_id=history[-1]["parent_case_id"] if history else None,
        mutation_round=round_number,
        mutation_operation=path[-1] if path else None,
        mutation_applied_operations=copy.deepcopy(path),
        mutation_state=copy.deepcopy(state),
        mutation_edit_diff=copy.deepcopy(history[-1]["edit_diff"]) if history else {},
        mutation_history=history,
        mutation_ancestor_case_ids=[_node_id(source, path[:i]) for i in range(len(path))],
        mutation_middle_cut=safe_middle_cut(source),
        mutation_fact_order_preserved=True,
        mutation_option_order="original_unrotated",
        mutation_result_selection="external_actual_response_only",
        mutation_previously_offered_stimulus_sha256=(
            [_state_stimulus_hash(source, s) for s in prior_offered_states] if path else []),
    )
    row["mutation_stimulus_sha256"] = stimulus_hash(row)
    return row


def _source_for_node(node: dict) -> dict:
    source_id = node.get("mutation_source_case_id")
    matches = [s for s in _registered_sources() if s["case_id"] == source_id]
    _require(len(matches) == 1, "Unknown or excluded mutation source")
    return matches[0]


def make_root(source_case: dict) -> dict:
    """Accept only an exact registered strict matched control, never a winner."""
    matches = [s for s in _registered_sources() if s["case_id"] == source_case.get("case_id")]
    _require(len(matches) == 1 and _canonical(source_case) == _canonical(matches[0]),
             "Root source must equal its frozen strict matched control")
    return _build_node(matches[0], [])


def build_roots() -> list[dict]:
    """Return 24 prospective root controls, without evaluating or selecting any."""
    return [_build_node(source, []) for source in _registered_sources()]


def validate_node(node: dict) -> None:
    """Replay the entire path and reject changed facts, labels, state or lineage."""
    source = _source_for_node(node)
    expected = _build_node(source, node.get("mutation_applied_operations"))
    _require(_canonical(node) == _canonical(expected),
             "Mutation node differs from deterministic source/path replay")


def available_edits(parent: dict) -> tuple[str, ...]:
    """Exactly two predeclared unused operations, or none after round 3."""
    validate_node(parent)
    return _available_operations(parent["mutation_applied_operations"])


def apply_edit(parent: dict, operation: str) -> dict:
    """Apply ONE available edit to an externally selected, unmodified parent."""
    operations = available_edits(parent)
    _require(operation in operations, "Edit is unavailable; no reuse or round 4 is allowed")
    source = _source_for_node(parent)
    child = _build_node(source, parent["mutation_applied_operations"] + [operation])
    _require(child["mutation_parent_case_id"] == parent["case_id"], "Parent link mismatch")
    return child


def propose_children(parent: dict) -> list[dict]:
    """Return both siblings; caller must retain and evaluate both before selection."""
    operations = available_edits(parent)
    children = [apply_edit(parent, operation) for operation in operations]
    _require(len({stimulus_hash(child) for child in children}) == len(children),
             "Sibling stimuli must differ in actual participant text/options")
    return children

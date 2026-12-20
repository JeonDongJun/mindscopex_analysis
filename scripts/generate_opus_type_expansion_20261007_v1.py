"""Bounded frontier generation of new trap/clean/CF development candidates.

Exact expression checks do NOT prove that the English questions mean those
expressions. A separate, answer-blind request must solve and audit every triplet.
The same model may do both requests; that is not independent-model validation.
No model behavior or causal-feature validity is claimed by this generator.
"""

# Long, frozen prompt strings are kept verbatim for request provenance.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from openrouter_common import (  # noqa: E402
    extract_content,
    http_json,
    load_dotenv,
    read_json,
    utc_now,
    write_json,
)

DATASET_ID = "opus_type_expansion_20261007_v1"
TYPES = ("relation", "premise", "role", "familiar")
TYPE_DESCRIPTION = {
    "relation": "A decisive quantitative relationship is omitted or reversed.",
    "premise": "An explicit prerequisite, exception, or feasibility rule is overlooked.",
    "role": "The requested entity/category/role is confused with a salient different one.",
    "familiar": "A familiar puzzle's default answer is reused despite an explicit changed rule.",
}
DEFAULT_SOURCES = (
    "experiments/assets/targeted_type_expansion_20261007_v2.json",
    "src/mindscopex_analysis/data/trap_clean_structural_expansion_dev_v1.json",
    "docs/reasoning_lure_taxonomy.md",
)
NUMERIC = re.compile(r"-?\d+(?:\.\d+)?\Z")
ID = re.compile(r"[a-z][a-z0-9_]{3,80}\Z")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
FUNC_NAMES = {"min", "max", "sum", "len", "union", "difference", "count_eq"}


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def exact_number(value: Any) -> str:
    """Only finite exact decimal labels; no rounding and no floating point."""
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError("Oracle_result_not_numeric")
    value = Fraction(value)
    if abs(value) > 1_000_000:
        raise ValueError("Oracle_result_out_of_bounds")
    denominator = value.denominator
    for prime in (2, 5):
        while denominator % prime == 0:
            denominator //= prime
    if denominator != 1:
        raise ValueError("Oracle_result_nonterminating_decimal")
    if value.denominator == 1:
        return str(value.numerator)
    integer, residue = divmod(abs(value.numerator), value.denominator)
    digits = []
    while residue:
        digit, residue = divmod(residue * 10, value.denominator)
        digits.append(str(digit))
    return ("-" if value < 0 else "") + str(integer) + "." + "".join(digits)


def facts_map(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(records, list) or not 1 <= len(records) <= 30:
        raise ValueError("Bounded_named_facts_required")
    values = {}
    for row in records:
        if set(row) != {"name", "value_json", "meaning"}:
            raise ValueError("Fact_schema_mismatch")
        name = row["name"]
        if not isinstance(name, str) or not ID.fullmatch(name) or name in FUNC_NAMES:
            raise ValueError("Unsafe_or_reserved_fact_name")
        if name in values or not isinstance(row["meaning"], str) or not row["meaning"].strip():
            raise ValueError("Duplicate_or_unexplained_fact")
        value = json.loads(row["value_json"])
        items = value if isinstance(value, list) else [value]
        if len(items) > 200 or any(
            isinstance(item, bool)
            or not isinstance(item, (int, str))
            or (isinstance(item, int) and abs(item) > 1_000_000)
            or (isinstance(item, str) and len(item) > 80)
            for item in items
        ):
            raise ValueError("Only_bounded_integer_or_string_fact_values_allowed")
        values[name] = value
    return values


def evaluate(expression: str, facts: dict[str, Any]) -> tuple[str, str]:
    """Interpret a tiny AST, never eval/exec, attributes, subscripts or arbitrary calls."""
    if not isinstance(expression, str) or not 1 <= len(expression) <= 500:
        raise ValueError("Bounded_expression_required")
    tree = ast.parse(expression, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 150 or not any(isinstance(n, ast.Name) and n.id in facts for n in nodes):
        raise ValueError("Expression_requires_named_facts_and_bounded_AST")
    names: dict[str, str] = {}

    def visit(node: ast.AST):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Name) and node.id in facts:
            return facts[node.id]
        if isinstance(node, ast.Constant) and (
            (
                isinstance(node.value, int)
                and not isinstance(node.value, bool)
                and abs(node.value) <= 1_000_000
            )
            or (isinstance(node.value, str) and len(node.value) <= 80)
        ):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            if not isinstance(value, (int, Fraction)) or isinstance(value, bool):
                raise ValueError("Unary_numeric_operand_required")
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            left, right = visit(node.left), visit(node.right)
            if not all(
                isinstance(v, (int, Fraction)) and not isinstance(v, bool) for v in (left, right)
            ):
                raise ValueError("Numeric_binary_operands_required")
            left, right = Fraction(left), Fraction(right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            else:
                value = left / right
            if abs(value) > 1_000_000 or value.denominator > 1_000_000:
                raise ValueError("Intermediate_expression_out_of_bounds")
            return value
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNC_NAMES
            and not node.keywords
        ):
            args = [visit(arg) for arg in node.args]
            name = node.func.id
            if name in {"len", "sum"} and len(args) == 1 and isinstance(args[0], list):
                if name == "len":
                    return len(args[0])
                if all(isinstance(v, (int, Fraction)) and not isinstance(v, bool) for v in args[0]):
                    return sum(args[0])
            if name in {"min", "max"}:
                items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
                if items and all(
                    isinstance(v, (int, Fraction)) and not isinstance(v, bool) for v in items
                ):
                    return (min if name == "min" else max)(items)
            if (
                name in {"union", "difference"}
                and len(args) == 2
                and all(isinstance(v, list) for v in args)
            ):
                values = (
                    set(args[0]) | set(args[1]) if name == "union" else set(args[0]) - set(args[1])
                )
                return sorted(values, key=lambda item: (type(item).__name__, str(item)))
            if name == "count_eq" and len(args) == 2 and isinstance(args[0], list):
                return sum(item == args[1] for item in args[0])
        raise ValueError("Forbidden_AST_or_function_signature")

    result = exact_number(visit(tree))

    class Shape(ast.NodeTransformer):
        def visit_Constant(self, node):  # noqa: N802
            return ast.copy_location(ast.Constant(value="LITERAL"), node)

        def visit_Name(self, node):  # noqa: N802
            if node.id not in FUNC_NAMES:
                if node.id not in names:
                    names[node.id] = f"v{len(names)}"
                return ast.copy_location(ast.Name(id=names[node.id], ctx=ast.Load()), node)
            return node

    shape = ast.dump(Shape().visit(tree), include_attributes=False)
    return result, shape


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:\.\d+)?", "NUM", text.casefold())).strip()


def validate_candidate(candidate: dict[str, Any], target_type: str) -> dict[str, Any]:
    fields = {
        "family_id",
        "primary_type",
        "semantic_family",
        "facts",
        "cf_facts",
        "gold_expression",
        "foil_expression",
        "cf_expression",
        "correct_answer",
        "lure_answer",
        "counterfactual_answer",
        "trap_question",
        "clean_question",
        "counterfactual_question",
        "question_target",
        "decisive_condition",
        "lure_cue",
        "reasoning_operation",
        "novelty_note",
        "familiar_default_rule",
        "clean_entailment_restatement",
        "cf_changed_condition",
    }
    if set(candidate) != fields or candidate["primary_type"] != target_type:
        raise ValueError("Candidate_schema_or_type_mismatch")
    if not ID.fullmatch(candidate["family_id"]) or not ID.fullmatch(candidate["semantic_family"]):
        raise ValueError("Unsafe_family_identifier")
    facts, cf_facts = facts_map(candidate["facts"]), facts_map(candidate["cf_facts"])
    if set(facts) != set(cf_facts) or facts == cf_facts:
        raise ValueError("CF_requires_explicit_changed_named_fact")
    checked = {}
    shapes = []
    for expression_key, answer_key, values in (
        ("gold_expression", "correct_answer", facts),
        ("foil_expression", "lure_answer", facts),
        ("cf_expression", "counterfactual_answer", cf_facts),
    ):
        answer = candidate[answer_key]
        if not isinstance(answer, str) or not NUMERIC.fullmatch(answer):
            raise ValueError("Bare_numeric_answer_required")
        gold, shape = evaluate(candidate[expression_key], values)
        if answer != gold:
            raise ValueError(f"Exact_oracle_label_mismatch:{answer_key}")
        checked[answer_key] = gold
        shapes.append(shape)
    if checked["correct_answer"] == checked["lure_answer"]:
        raise ValueError("Gold_and_hypothesized_foil_must_differ")
    if checked["correct_answer"] == checked["counterfactual_answer"]:
        raise ValueError("Counterfactual_must_change_gold")
    texts = []
    for key in ("trap_question", "clean_question", "counterfactual_question"):
        text = candidate[key]
        if not isinstance(text, str) or "?" not in text or not 12 <= len(text.split()) <= 180:
            raise ValueError("Bounded_complete_question_required")
        if re.search(r"answer\s*:|answer (?:is|with)|correct (?:answer|result) is", text, re.I):
            raise ValueError("Answer_leak_or_format_instruction")
        texts.append(text.strip())
    if len(set(normalize_text(text) for text in texts)) < 3:
        raise ValueError("Triplet_texts_must_differ_beyond_numbers")
    for key in fields - {"facts", "cf_facts"}:
        if not isinstance(candidate[key], str) or len(candidate[key]) > 4000:
            raise ValueError("Bounded_string_metadata_required")
    return {
        "exact_declared_expression_valid": True,
        "natural_language_grounding_machine_verified": False,
        "oracle_answers": checked,
        "oracle_shapes": shapes,
        "structural_fingerprint": sha_bytes(json.dumps(shapes).encode()),
        "cf_changed_facts": [
            {"name": name, "old": facts[name], "new": cf_facts[name]}
            for name in sorted(facts)
            if facts[name] != cf_facts[name]
        ],
        "cf_matches_hypothesized_lure": checked["counterfactual_answer"] == checked["lure_answer"],
    }


def schema(field: str, properties: dict[str, Any], count: int) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"opus_type_expansion_{field}",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    field: {
                        "type": "array",
                        "minItems": count,
                        "maxItems": count,
                        "items": {
                            "type": "object",
                            "properties": properties,
                            "required": list(properties),
                            "additionalProperties": False,
                        },
                    }
                },
                "required": [field],
            },
        },
    }


def proposal_schema(count: int) -> dict[str, Any]:
    fact_schema = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {key: {"type": "string"} for key in ("name", "value_json", "meaning")},
            "required": ["name", "value_json", "meaning"],
            "additionalProperties": False,
        },
    }
    keys = (
        "family_id primary_type semantic_family gold_expression foil_expression cf_expression "
        "correct_answer lure_answer counterfactual_answer trap_question clean_question "
        "counterfactual_question question_target decisive_condition lure_cue reasoning_operation "
        "novelty_note familiar_default_rule clean_entailment_restatement cf_changed_condition"
    ).split()
    props = {key: {"type": "string"} for key in keys}
    props["primary_type"] = {"type": "string", "enum": list(TYPES)}
    props.update({"facts": fact_schema, "cf_facts": fact_schema})
    return schema("candidates", props, count)


REVIEW_CHECKS = (
    "unambiguous",
    "same_facts_trap_clean",
    "same_target_trap_clean",
    "clean_no_answer_leak",
    "clean_no_new_calculation_or_numeric_hint",
    "cf_changed_premise_grounded",
    "novel_rule_not_name_number_swap",
)


def review_schema(count: int) -> dict[str, Any]:
    props = {
        key: {"type": "string"}
        for key in (
            "family_id",
            "trap_answer",
            "clean_answer",
            "counterfactual_answer",
            "issue",
            "grounding_reason",
        )
    }
    props.update({key: {"type": ["boolean", "null"]} for key in REVIEW_CHECKS})
    return schema("verdicts", props, count)


def source_snapshot(paths: list[Path]) -> dict[str, Any]:
    files, refs = [], []
    for path in paths:
        raw = path.read_bytes()
        files.append(
            {
                "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "sha256": sha_bytes(raw),
                "bytes": len(raw),
            }
        )
        if path.suffix == ".json":
            payload = json.loads(raw)
            seen = set()
            for case in payload.get("cases", []):
                family = (
                    case.get("semantic_group") or case.get("semantic_family") or case.get("family")
                )
                if family in seen or case.get("condition") not in (None, "trap"):
                    continue
                seen.add(family)
                refs.append(
                    {
                        "source": files[-1]["path"],
                        "family": family,
                        "primary_type": case.get("primary_type"),
                        "question": case.get("question"),
                        "reasoning_operation": case.get("reasoning_operation"),
                        "oracle_algorithm": case.get("mathematical_reference", {}).get("algorithm"),
                    }
                )
    return {"files": files, "existing_lineage_references": refs}


def proposal_prompt(kind: str, count: int, refs: dict, accepted: list[dict]) -> str:
    return (
        f"Create exactly {count} NEW English numeric trap/clean/counterfactual triplets for type '{kind}': "
        + TYPE_DESCRIPTION[kind]
        + "\nEach must have a genuinely different decisive rule or relation from references AND the other candidates. "
        "New names, story settings, or numbers alone do not create a new semantic family. Do not claim independent cognitive mechanisms. "
        "Avoid repeating existing price-difference, doubling, machines/widgets, race-overtaking, dead-cat, months, "
        "weighted means, fixed fee, overlapping clubs, conditional diagnostic tests, key-route, reserve, driver capacity, "
        "warranty exclusion, named-clock, ownership, opponent-card, passenger-role, shaft checkpoint, denomination-ban, "
        "handshake/day, or blind-host Monty rules. Similar broad types are fine; rules must meaningfully differ. "
        "For familiar type name the known default rule in familiar_default_rule and an explicit stipulated variation; "
        "otherwise use an empty familiar_default_rule.\n"
        "Keep all world assumptions explicit and uniquely solvable. A trap foregrounds a plausible wrong cue while retaining the decisive fact. "
        "Clean asks EXACTLY the same target and uses exactly the same facts; it may restate an entailed role/requirement link, "
        "but must not supply a new numeric intermediate result, a calculation recipe, the final answer, or new independent fact. "
        "List the entailed restatement in clean_entailment_restatement (empty if only fact order changed). "
        "CF explicitly changes a named fact/rule and gives a different correct answer; preferably the trap's hypothesized foil. "
        "The clean/CF must differ meaningfully in text, not just a substituted numeral. "
        "Questions have no answer-format instruction or 'Answer:' delimiter; code adds the same instruction later. "
        "Use short natural situations, 12-180 words each, one bare numeric requested quantity. Vary correct-answer first digits.\n"
        "EXACT ORACLE DSL: facts and cf_facts are arrays {name,value_json,meaning}; name lowercase snake_case >=4 chars; "
        "value_json is a JSON integer, string, or list of integers/strings. Same fact names in both, at least one changed value. "
        "Equations may reference names, bounded integer constants and + - * /; min,max,sum,len,union(list,list),difference(list,list), "
        "count_eq(list,value) are the ONLY functions. No subscripts, attributes, comprehensions, comparison, conditionals, powers, "
        "floats, modulo, exec, or library calls. len(union(list_a,list_b)) is allowed. Exact decimals must terminate. "
        "gold_expression and foil_expression use facts; cf_expression uses cf_facts. correct_answer/lure_answer/counterfactual_answer "
        "must match exact calculations and be bare canonical decimal strings. These expressions are metadata, never question text. "
        "No opaque assumed real-world mechanisms; uncertain premises should not be proposed.\n"
        + json.dumps(
            {
                "references": refs["existing_lineage_references"],
                "already_accepted": [
                    {
                        "family_id": row["candidate"]["family_id"],
                        "question": row["candidate"]["trap_question"],
                        "reasoning_operation": row["candidate"]["reasoning_operation"],
                    }
                    for row in accepted
                ],
            },
            ensure_ascii=False,
        )
    )


def review_prompt(candidates: list[dict], refs: dict) -> str:
    # Deliberately omit all expected answers, oracle expressions and named oracle values.
    visible = [
        {
            key: row[key]
            for key in (
                "family_id",
                "primary_type",
                "trap_question",
                "clean_question",
                "counterfactual_question",
            )
        }
        for row in candidates
    ]
    return (
        "BLIND AUDIT: no proposed correct answers are provided. Solve each of the three English questions separately. "
        "Return bare numeric answers and a brief grounding explanation. Do not trust the author's metadata or novelty claim. "
        "Check unique interpretation and explicit assumptions; trap/clean identical underlying facts and requested target; "
        "clean adds no independent fact, final answer, numeric intermediate or complete calculation recipe. "
        "An entailed nonnumeric role/requirement restatement is allowed. Check that CF actually changes a premise and remains solvable. "
        "Reject mere changed names/numbers/settings or paraphrases of a reference or another candidate. "
        "Check every claimed familiar-puzzle default against its explicitly changed rule. Use null for a check you cannot establish; "
        "such items remain pending rather than being silently accepted. Do not grade whether any LLM will fall for the lure. "
        "Provide every requested family_id exactly once.\n"
        + json.dumps(
            {"triplets": visible, "existing_lineages": refs["existing_lineage_references"]},
            ensure_ascii=False,
        )
    )


def review_decision(candidate: dict, verdict: dict) -> tuple[str, list[str]]:
    reasons, unknown_answers = [], []
    for source, expected in (
        ("trap_answer", "correct_answer"),
        ("clean_answer", "correct_answer"),
        ("counterfactual_answer", "counterfactual_answer"),
    ):
        answer = verdict.get(source)
        if not isinstance(answer, str) or not NUMERIC.fullmatch(answer):
            unknown_answers.append(f"Review_answer_unknown:{source}")
        elif answer != candidate[expected]:
            reasons.append(f"Blind_answer_disagrees:{source}")
    reasons.extend(f"Review_rejected:{key}" for key in REVIEW_CHECKS if verdict.get(key) is False)
    if reasons:
        return "REVIEW_REJECT", reasons
    unknown = unknown_answers + [f"Review_unknown:{key}" for key in REVIEW_CHECKS if verdict.get(key) is not True]
    return ("REVIEW_PENDING", unknown) if unknown else ("REVIEW_ACCEPT", [])


def duplicate_reason(
    candidate: dict, checked: dict, accepted: list[dict], refs: dict
) -> str | None:
    for old in accepted:
        previous = old["candidate"]
        if (
            candidate["family_id"] == previous["family_id"]
            or candidate["semantic_family"] == previous["semantic_family"]
        ):
            return "Duplicate_declared_family"
        score = SequenceMatcher(
            None,
            normalize_text(candidate["trap_question"]),
            normalize_text(previous["trap_question"]),
        ).ratio()
        if score >= 0.87 or (
            score >= 0.70
            and checked["structural_fingerprint"] == old["oracle"]["structural_fingerprint"]
        ):
            return "Probable_number_or_wording_clone"
    for ref in refs["existing_lineage_references"]:
        if (
            SequenceMatcher(
                None,
                normalize_text(candidate["trap_question"]),
                normalize_text(ref["question"] or ""),
            ).ratio()
            >= 0.87
        ):
            return "Probable_reference_clone"
    return None


def build_dataset(accepted: list[dict], model: str, reviewer: str, plan: dict) -> dict:
    cases, templates = [], []
    counts = Counter()
    for item in accepted:
        row, oracle = item["candidate"], item["oracle"]
        kind = row["primary_type"]
        counts[kind] += 1
        # Predeclared whole-family split, never split numeric variants across partitions.
        split = "internal_heldout_development" if counts[kind] % 5 == 0 else "discovery"
        pair = f"opus1007_{kind}_{row['family_id']}"
        templates.append(
            {
                "family": row["family_id"],
                "semantic_family": row["semantic_family"],
                "primary_type": kind,
                "source_split": split,
                "oracle": oracle,
                "review": item["review"],
                "candidate": row,
            }
        )
        for condition in ("trap", "clean", "counterfactual"):
            is_cf = condition == "counterfactual"
            answer = row["counterfactual_answer"] if is_cf else row["correct_answer"]
            foil = row["correct_answer"] if is_cf else row["lure_answer"]
            # Existing behavior runner appends its pinned native suffix exactly once.
            question = row[f"{condition}_question"].strip()
            cases.append(
                {
                    "case_id": f"{pair}__{condition}",
                    "pair_id": pair,
                    "template_id": row["family_id"],
                    "family": row["family_id"],
                    "semantic_id": row["family_id"],
                    "semantic_family": row["semantic_family"],
                    "semantic_group": row["semantic_family"],
                    "primary_type": kind,
                    "target_type": kind,
                    "condition": condition,
                    "question": question,
                    "prompt": question,
                    "correct_answer": answer,
                    "lure_answer": foil,
                    "split": "safety_only" if is_cf else split,
                    "source_split": split,
                    "source_origin": "frontier_generated_declared_rules_exact_expression_blind_review",
                    "proposer_model": model,
                    "reviewer_model": reviewer,
                    "screening_status": "blind_review_accepted_behavior_unvalidated",
                    "same_facts_as_paired_trap": not is_cf,
                    "same_facts_claim_scope": "blind_semantic_review_not_literal_machine_proof",
                    "same_answer_as_paired_trap": not is_cf,
                    "counterfactual_answer_changes": is_cf,
                    "clean_entailment_restatement": row["clean_entailment_restatement"],
                    "clean_type": "entailed_nonnumeric_restatement"
                    if row["clean_entailment_restatement"]
                    else "same_facts_refocus",
                    "decisive_condition": row["decisive_condition"],
                    "lure_cue": row["lure_cue"],
                    "reasoning_operation": row["reasoning_operation"],
                    "novelty_note": row["novelty_note"],
                    "model_behavior_validated": False,
                    "hypothesized_foil_observed": False,
                    "feature_selection_allowed_before_behavior_gate": False,
                    "known_development": True,
                    "independent_final_test": False,
                    "published_benchmark_validation": False,
                    "mathematical_reference": {
                        "facts": row["cf_facts"] if is_cf else row["facts"],
                        "expression": row["cf_expression"] if is_cf else row["gold_expression"],
                        "exact_declared_expression_valid": True,
                        "natural_language_grounding_machine_verified": False,
                    },
                }
            )
    return {
        "dataset_id": DATASET_ID,
        "schema_version": 1,
        "task_kind": "crt",
        "scoring": "logprob_margin",
        "cases": cases,
        "templates": templates,
        "n_pairs": len(accepted),
        "n_cases": len(cases),
        "declared_family_counts": dict(counts),
        "independence_unit": "declared_semantic_family_requires_adjudication",
        "conditions": ["trap", "clean", "counterfactual"],
        "model_behavior_validated": False,
        "independent_final_test": False,
        "generation_plan_sha256": sha_bytes(json.dumps(plan, sort_keys=True).encode()),
        "split_recipe": "Within each type, every fifth accepted whole family is internal heldout; CF safety-only; no feature fit before behavior gate.",
        "interpretation_limit": "Synthetic development candidates, not an external validated benchmark. Exact declared expressions are checked, not mechanically proven English grounding. Same-model separate answer-blind review is not independent-model verification. New named templates are not proof of independent cognitive mechanisms or observed lure behavior.",
    }


def call_recorded(
    key: str,
    model: str,
    prompt: str,
    response_schema: dict,
    label: str,
    directory: Path,
    state: dict,
    plan: dict,
    checkpoint: Path,
) -> dict:
    """Persist request before network and raw response before parsing; never persist headers/key."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Design or audit rigorous synthetic reasoning controls. Return the requested JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": response_schema,
        "max_tokens": plan["max_tokens"],
        "temperature": 0,
        "reasoning": {"effort": "high", "exclude": True},
    }
    # UTF-8 bytes plus special-token allowance conservatively bound ordinary input token count.
    input_bound = len(json.dumps(payload, ensure_ascii=False).encode()) + 1024
    reserve = (
        input_bound * plan["prompt_usd_per_million"]
        + plan["max_tokens"] * plan["completion_usd_per_million"]
    ) / 1_000_000
    if (
        state["request_count"] >= plan["max_requests"]
        or state["budget_charged_usd"] + reserve > plan["max_cost_usd"]
    ):
        raise RuntimeError("Bounded_API_budget_exhausted_before_request")
    number = state["request_count"] + 1
    stem = f"{number:03}_{label}"
    request_path, response_path = (
        directory / f"{stem}_request.json",
        directory / f"{stem}_response.json",
    )
    record = {
        "label": label,
        "model": model,
        "started_at": utc_now(),
        "payload": payload,
        "maximum_reserved_cost_usd": reserve,
        "request_index": number,
        "status": "in_flight",
    }
    write_json(request_path, record)
    state["request_count"] = number
    # Unknown/failed responses retain the conservative reserve: a crash never resets spend to zero.
    state["budget_charged_usd"] += reserve
    state["requests"].append(
        {
            "label": label,
            "request": request_path.name,
            "response": response_path.name,
            "status": "in_flight",
            "reserve_usd": reserve,
        }
    )
    write_json(checkpoint, state)
    try:
        response = http_json(
            API_URL,
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "HTTP-Referer": "https://github.com/epoko77-ai/im-not-ai",
                "X-Title": "MindScopeX Opus type expansion 20261007",
            },
            payload=payload,
            timeout=plan["timeout_seconds"],
        )
    except Exception as error:
        # Exception strings can contain provider URLs/body; store only safe class and numeric HTTP status.
        write_json(
            response_path,
            {
                "finished_at": utc_now(),
                "exception_type": type(error).__name__,
                "http_status": getattr(error, "code", None),
                "raw_response_available": False,
            },
        )
        state["requests"][-1]["status"] = "network_failed_unknown_cost"
        write_json(checkpoint, state)
        raise RuntimeError("OpenRouter_request_failed_raw_safe_metadata_saved") from None
    write_json(response_path, {"finished_at": utc_now(), "raw_response": response})
    entry = state["requests"][-1]
    entry.update(
        {
            "status": "response_saved",
            "request_sha256": sha_bytes(request_path.read_bytes()),
            "response_sha256": sha_bytes(response_path.read_bytes()),
            "usage": response.get("usage"),
            "resolved_model": response.get("model"),
            "response_id": response.get("id"),
        }
    )
    actual_cost = (response.get("usage") or {}).get("cost")
    if isinstance(actual_cost, (int, float)) and math.isfinite(actual_cost) and actual_cost >= 0:
        state["budget_charged_usd"] += actual_cost - reserve
        state["reported_cost_usd"] += actual_cost
    write_json(checkpoint, state)
    if state["budget_charged_usd"] > plan["max_cost_usd"]:
        raise RuntimeError("Provider_reported_cost_exceeded_conservative_reservation")
    if response.get("error") or not response.get("choices"):
        entry["status"] = "provider_error_response_saved"
        write_json(checkpoint, state)
        raise RuntimeError("Provider_error_raw_response_saved")
    try:
        content = extract_content(response["choices"][0]["message"])
        result = json.loads(content)
    except (KeyError, TypeError, ValueError):
        entry["status"] = "json_parse_failed_response_saved"
        write_json(checkpoint, state)
        raise RuntimeError("Provider_JSON_parse_failed_raw_response_saved") from None
    entry["status"] = "parsed"
    entry["parsed"] = result
    write_json(checkpoint, state)
    return result


def parsed_call_or_reuse(
    key, model, prompt, response_schema, label, directory, state, plan, checkpoint
):
    # Resume exact previously parsed requests; no needless regeneration/review API replay.
    previous = [
        entry
        for entry in state["requests"]
        if entry.get("label") == label and entry.get("status") == "parsed"
    ]
    if previous:
        entry = previous[-1]
        request_path = directory / entry["request"]
        response_path = directory / entry["response"]
        if (
            sha_bytes(request_path.read_bytes()) != entry["request_sha256"]
            or sha_bytes(response_path.read_bytes()) != entry["response_sha256"]
        ):
            raise ValueError("Resume_request_response_hash_mismatch")
        request = read_json(request_path)["payload"]
        if (
            request["model"] != model
            or request["messages"][1]["content"] != prompt
            or request["response_format"] != response_schema
        ):
            raise ValueError("Resume_request_semantics_changed")
        return entry["parsed"]
    before = len(state["requests"])
    try:
        return call_recorded(
            key, model, prompt, response_schema, label, directory, state, plan, checkpoint
        )
    finally:
        if len(state["requests"]) > before:
            state["requests"][-1]["label"] = label
            write_json(checkpoint, state)


def run(options: argparse.Namespace) -> dict:
    sources = (
        [Path(value).resolve() for value in options.source]
        if options.source
        else [ROOT / value for value in DEFAULT_SOURCES]
    )
    refs = source_snapshot(sources)
    plan = {
        "dataset_id": DATASET_ID,
        "proposer_model": options.model,
        "reviewer_model": options.reviewer or options.model,
        "groups_per_type": options.groups_per_type,
        "types": list(TYPES),
        "max_batches_per_type": options.max_batches_per_type,
        "max_requests": options.max_requests,
        "max_cost_usd": options.max_cost,
        "max_tokens": options.max_tokens,
        "timeout_seconds": options.timeout,
        "prompt_usd_per_million": options.prompt_usd_per_million,
        "completion_usd_per_million": options.completion_usd_per_million,
        "references": refs,
        "script_sha256": sha_bytes(Path(__file__).read_bytes()),
        "model_catalog_sha256": sha_bytes(Path(options.model_catalog).read_bytes())
        if options.model_catalog
        else None,
        "dry_run_does_not_read_key": True,
        "same_model_review_is_independent_model_validation": False,
    }
    directory = Path(options.audit_dir).resolve()
    asset = Path(options.output).resolve()
    if options.dry_run:
        return {
            "plan": plan,
            "target_triplets": 4 * options.groups_per_type,
            "target_cases": 12 * options.groups_per_type,
            "network_calls": 0,
            "writes": 0,
            "api_key_read": False,
            "output": str(asset),
            "audit_dir": str(directory),
        }
    checkpoint = directory / "checkpoint.json"
    if checkpoint.exists():
        if not options.resume:
            raise ValueError("Existing_checkpoint_requires_explicit_resume")
        state = read_json(checkpoint)
        if state["plan"] != plan:
            raise ValueError("Frozen_generation_plan_changed_on_resume")
    else:
        if options.resume:
            raise ValueError("Resume_checkpoint_missing")
        if asset.exists():
            raise ValueError("Refuse_overwriting_existing_dataset")
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "started_at": utc_now(),
            "plan": plan,
            "request_count": 0,
            "reported_cost_usd": 0.0,
            "budget_charged_usd": 0.0,
            "requests": [],
            "accepted": [],
            "rejected": [],
            "pending": [],
            "completed_batches": [],
        }
        write_json(directory / "source_snapshot.json", refs)
        write_json(checkpoint, state)
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY_missing")
    for kind in TYPES:
        for batch in range(options.max_batches_per_type):
            label = f"{kind}_{batch + 1:02}"
            if label in state["completed_batches"]:
                continue
            already = sum(row["candidate"]["primary_type"] == kind for row in state["accepted"])
            count = (
                min(1, options.groups_per_type - already)
                if batch == 0
                else options.groups_per_type - already
            )
            if count <= 0 or (options.smoke and batch > 0):
                break
            proposed = parsed_call_or_reuse(
                key,
                options.model,
                proposal_prompt(kind, count, refs, state["accepted"]),
                proposal_schema(count),
                f"{label}_propose",
                directory,
                state,
                plan,
                checkpoint,
            )
            candidates = proposed.get("candidates", [])
            if (
                len(candidates) != count
                or len({row.get("family_id") for row in candidates}) != count
            ):
                raise ValueError("Proposal_count_and_unique_family_ids_required")
            valid, checked = [], {}
            for candidate in candidates:
                try:
                    oracle = validate_candidate(candidate, kind)
                    reason = duplicate_reason(candidate, oracle, state["accepted"], refs)
                    if reason:
                        raise ValueError(reason)
                    checked[candidate["family_id"]] = oracle
                    valid.append(candidate)
                except (ValueError, TypeError, KeyError, ZeroDivisionError, SyntaxError) as error:
                    state["rejected"].append(
                        {
                            "batch": label,
                            "status": "STRUCTURE_REJECT",
                            "candidate": candidate,
                            "reasons": [str(error)],
                        }
                    )
            if valid:
                reviewed = parsed_call_or_reuse(
                    key,
                    plan["reviewer_model"],
                    review_prompt(valid, refs),
                    review_schema(len(valid)),
                    f"{label}_review",
                    directory,
                    state,
                    plan,
                    checkpoint,
                )
                verdicts = reviewed.get("verdicts", [])
                mapping = {row.get("family_id"): row for row in verdicts}
                if (
                    len(mapping) != len(valid)
                    or len(verdicts) != len(valid)
                    or set(mapping) != set(checked)
                ):
                    raise ValueError("Every_blind_review_family_exactly_once_required")
                # Also screen candidates accepted earlier in this batch; LLM review checks semantic novelty.
                for candidate in valid:
                    family = candidate["family_id"]
                    verdict = mapping[family]
                    status, reasons = review_decision(candidate, verdict)
                    duplicate = duplicate_reason(
                        candidate, checked[family], state["accepted"], refs
                    )
                    if duplicate:
                        status, reasons = "STRUCTURE_REJECT", [duplicate]
                    item = {
                        "batch": label,
                        "status": status,
                        "candidate": candidate,
                        "oracle": checked[family],
                        "review": verdict,
                        "reasons": reasons,
                    }
                    state[
                        "accepted"
                        if status == "REVIEW_ACCEPT"
                        else "pending"
                        if status == "REVIEW_PENDING"
                        else "rejected"
                    ].append(item)
            state["completed_batches"].append(label)
            write_json(checkpoint, state)
            # Checkpointed candidates are useful even when fewer than the target survive.
            dataset = build_dataset(state["accepted"], options.model, plan["reviewer_model"], plan)
            write_json(directory / "accepted_candidates_preview.json", dataset)
            print(
                json.dumps(
                    {
                        "batch": label,
                        "accepted_triplets": len(state["accepted"]),
                        "rejected": len(state["rejected"]),
                        "pending": len(state["pending"]),
                        "requests": state["request_count"],
                        "cost_usd": round(state["budget_charged_usd"], 6),
                    }
                ),
                flush=True,
            )
    dataset = build_dataset(state["accepted"], options.model, plan["reviewer_model"], plan)
    if not dataset["cases"]:
        raise RuntimeError("No_accepted_triplets_raw_rejections_preserved")
    if options.smoke:
        return {
            "smoke_preview": str(directory / "accepted_candidates_preview.json"),
            "accepted_triplets": len(state["accepted"]),
            "accepted_per_type": dataset["declared_family_counts"],
            "requests": state["request_count"],
            "budget_charged_usd": state["budget_charged_usd"],
            "official_asset_written": False,
            "resume_for_expansion": True,
        }
    if asset.exists() and read_json(asset) != dataset:
        raise ValueError("Refuse_overwriting_different_existing_dataset")
    write_json(asset, dataset)
    state["finished_at"] = utc_now()
    state["output"] = {
        "path": str(asset),
        "sha256": sha_bytes(asset.read_bytes()),
        "triplets": len(state["accepted"]),
        "cases": len(dataset["cases"]),
    }
    write_json(checkpoint, state)
    return {
        "output": state["output"],
        "accepted_per_type": dataset["declared_family_counts"],
        "requests": state["request_count"],
        "reported_cost_usd": state["reported_cost_usd"],
        "budget_charged_usd": state["budget_charged_usd"],
        "behavior_validated": False,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Exact externally verified OpenRouter model ID."
    )
    parser.add_argument("--reviewer", help="Separate answer-blind request; defaults to same model.")
    parser.add_argument("--groups-per-type", type=int, default=5)
    parser.add_argument("--max-batches-per-type", type=int, default=2)
    parser.add_argument("--max-requests", type=int, default=16)
    parser.add_argument("--max-cost", type=float, default=5.0)
    parser.add_argument("--max-tokens", type=int, default=12000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--prompt-usd-per-million", type=float, required=True)
    parser.add_argument("--completion-usd-per-million", type=float, required=True)
    parser.add_argument(
        "--model-catalog", help="Local official model metadata snapshot for provenance."
    )
    parser.add_argument(
        "--source", action="append", help="Pinned local reference; repeat to override defaults."
    )
    parser.add_argument("--audit-dir", default=str(ROOT / "results" / "analysis" / DATASET_ID))
    parser.add_argument(
        "--output", default=str(ROOT / "experiments" / "assets" / f"{DATASET_ID}.json")
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Generate/audit one family per type; preview only, then --resume without --smoke expands under the same frozen budget.",
    )
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args(argv)
    if not 1 <= options.groups_per_type <= 10 or not 1 <= options.max_batches_per_type <= 5:
        parser.error("Require 1-10 groups per type and 1-5 batches per type.")
    if options.max_requests < 1 or not 1000 <= options.max_tokens <= 32000:
        parser.error("Positive request cap and 1000-32000 maximum output tokens required.")
    if any(
        not math.isfinite(value) or value <= 0
        for value in (
            options.max_cost,
            options.prompt_usd_per_million,
            options.completion_usd_per_million,
            options.timeout,
        )
    ):
        parser.error("Finite positive prices, cost cap, and timeout required.")
    return options


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))

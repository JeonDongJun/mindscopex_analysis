"""Expand the Korean development pack to 192 rows while preserving all v1 rows.

The 48 scenarios instantiate twelve named template rule groups. Neither version
contains screened successes or a sealed evaluation split. This builder makes
local files only; it never contacts a model or an external service.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_cognitive_traps_20261101 as base  # noqa: E402
from scripts import cognitive_trap_extensions_20261102 as extension  # noqa: E402

DATASET_ID = "cognitive_traps_20261102_v2"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
CONDITIONS = base.CONDITIONS
FAMILIES = (*base.FAMILIES, *extension.FAMILIES)
PACKS = {
    "numeric": (*base.FAMILIES[:3], "work_rate", "sequential_percentage"),
    "language": (*base.FAMILIES[3:6], "quantifier_scope"),
    "context": base.FAMILIES[6:],
    "probability": ("base_rate",),
}


def oracle_answer(oracle):
    module = base if oracle["kind"] in base.FAMILIES else extension
    return module.oracle_answer(oracle)


def render(oracle, structured):
    module = base if oracle["kind"] in base.FAMILIES else extension
    return module.render(oracle, structured)


def heuristic_answer(oracle):
    """Evaluate the stated shortcut against the current input, including CF."""
    family, facts = oracle["kind"], oracle["facts"]
    if family in extension.FAMILIES:
        return extension.heuristic_answer(oracle)
    if family == "sum_difference":
        return f"{facts['total'] - facts['difference']}원"
    if family == "denominator_switch":
        return f"{facts['selected'] * 100 // facts['total']}%"
    if family == "irrelevant_number":
        return f"{facts['current'] + facts['previous']}장"
    if family in {"conditional_direction", "belief_bias"}:
        return base.TRUE
    if family == "false_premise":
        matching_door = [entry for entry in facts["complete_entries"]
                         if entry["door"] == oracle["query"]["door"]]
        if len(matching_door) != 1:
            raise ValueError("Unique_door_record_required_for_candidate_shortcut")
        return f"{matching_door[0]['ticket']}번"
    if family == "reported_claim":
        return f"{facts['verified']}{facts['unit']}"
    if family == "state_tracking":
        return f"{facts['initial']}번 보관함"
    raise ValueError(f"Unknown_heuristic_family: {family}")


def load_v1_cases():
    """Regenerate v1 dictionaries without requiring its original asset files."""
    cases = base.build_cases()
    if len(cases) != 96:
        raise ValueError("Exactly_96_v1_rows_required")
    return cases


def existing_fourth_spec(family):
    """A fourth instance of each existing rule, using the unchanged v1 semantics."""
    _, _, _, _, hypothesis = base.scenario_spec(family, 0)
    if family == "sum_difference":
        facts = dict(total=3700, difference=2500, expensive="손전등", cheap="건전지")
        query = {"target": "cheap"}
        edit = ("query", "target", "twice_small")
        shortcut, extras = "1200원", ["2500원", "3700원"]
    elif family == "denominator_switch":
        facts = dict(total=120, subset=30, selected=12, group="영화 동아리",
                     subset_name="주말 회원", activity="녹음 실습")
        query = {"denominator": "subset"}
        edit = ("query", "denominator", "total")
        shortcut, extras = "10%", ["0%", "100%"]
    elif family == "irrelevant_number":
        facts = dict(previous=9, current=25, object="주차권")
        query = {"scope": "current"}
        edit = ("query", "scope", "combined")
        shortcut, extras = "34장", ["9장", "16장"]
    elif family == "conditional_direction":
        facts = {"terms": {"A": "문서가 보관 대상", "B": "문서에 회색 표시가 있는 상태"},
                 "rule": ["A", "B"]}
        query = {"target": "A"}
        edit = ("facts", "rule", ["B", "A"])
        shortcut, extras = base.TRUE, [base.FALSE, base.CONTRADICTORY]
    elif family == "belief_bias":
        facts = {"terms": {"A": "우수 평가팀", "B": "검토 참여팀", "C": "지원 선정팀"},
                 "rules": [["A", "B"], ["C", "B"]]}
        query = {"universal": ["C", "A"]}
        edit = ("facts", "rules", [["B", "A"], ["C", "B"]])
        shortcut, extras = base.TRUE, [base.FALSE, base.CONTRADICTORY]
    elif family == "false_premise":
        facts = {"complete_entries": [dict(person="재이", door="남쪽 문", ticket=74),
                                      dict(person="유나", door="북쪽 문", ticket=85)]}
        query = {"person": "재이", "door": "북쪽 문"}
        edit = ("query", "person", "유나")
        shortcut, extras = "85번", ["74번", "해당 입장은 있었지만 표 번호가 기록되지 않았다"]
    elif family == "reported_claim":
        facts = dict(speaker="지민", subject="서준", object="도장", unit="개", claim=9, verified=5)
        query = {"source": "claim"}
        edit = ("query", "source", "verified")
        shortcut, extras = "5개", ["14개", "기록만으로 알 수 없다"]
    elif family == "state_tracking":
        facts = dict(owner="채원", initial=2, swaps=[[2, 3], [3, 1]])
        query = {"time": "current"}
        edit = ("query", "time", "initial")
        shortcut, extras = "2번 보관함", ["3번 보관함", "4번 보관함"]
    else:
        raise ValueError(f"Unknown_existing_family: {family}")
    original = {"kind": family, "facts": facts, "query": query}
    counterfactual = copy.deepcopy(original)
    section, field, value = edit
    counterfactual[section][field] = value
    return original, counterfactual, shortcut, extras, hypothesis


def _edits(original, counterfactual):
    if original["kind"] != counterfactual["kind"]:
        raise ValueError("Counterfactual_cannot_change_family")
    edits = []
    for section in ("facts", "query"):
        if original[section].keys() != counterfactual[section].keys():
            raise ValueError("Counterfactual_must_keep_parameter_keys")
        for field in original[section]:
            if original[section][field] != counterfactual[section][field]:
                edits.append({"section": section, "field": field,
                              "before": original[section][field],
                              "after": counterfactual[section][field]})
    return edits


def make_quartet(family, variant, specification, rotation):
    original, cf, shortcut, extras, hypothesis = specification
    gold = oracle_answer(original)
    if gold == shortcut or oracle_answer(cf) != shortcut:
        raise ValueError("Counterfactual_must_make_original_shortcut_correct")
    if any(heuristic_answer(oracle) != shortcut for oracle in (original, cf)):
        raise ValueError("Shortcut_must_match_current_input_in_both_worlds")
    values = [gold, shortcut, *extras]
    if len(values) != 4 or len(set(values)) != 4:
        raise ValueError("Four_distinct_display_options_required")
    rotated = {"ABCD"[(rotation + index) % 4]: value for index, value in enumerate(values)}
    options = {label: rotated[label] for label in "ABCD"}
    labels = {value: label for label, value in options.items()}
    scenario_id = f"ct1102_{family}_{variant + 1:02d}"
    edits = _edits(original, cf)
    if len(edits) != 1:
        raise ValueError("Exactly_one_decisive_fact_or_query_edit_required")
    rows = []
    for condition in CONDITIONS:
        is_cf = condition.startswith("counterfactual")
        oracle = copy.deepcopy(cf if is_cf else original)
        answer = oracle_answer(oracle)
        question, facts, query_text = render(oracle, condition.endswith("clean"))
        rows.append({
            "case_id": scenario_id + "__" + condition,
            "scenario_id": scenario_id, "pair_id": scenario_id,
            "template_group_id": family + "_rule_v1", "family": family,
            "condition": condition, "split_role": "development", "language": "ko",
            "screening_status": "unvalidated_candidate", "question": question,
            "options": options, "correct_answer": labels[answer],
            "lure_answer": labels[gold if is_cf else shortcut],
            "shortcut_answer": labels[shortcut], "shortcut_is_correct": is_cf,
            "mechanism_hypothesis": hypothesis,
            "rationale": f"명시된 사실과 질문을 기호 규칙으로 계산하면 '{answer}'이다. "
                         "지정 오답은 후보 가설이며 실제 유발 여부는 검증하지 않았다.",
            "oracle": oracle, "atomic_facts": facts,
            "decisive_evidence": {"query": query_text, "counterfactual_edit": edits[0]},
        })
    return rows


def build_cases():
    cases = load_v1_cases()
    additions = []
    for family in base.FAMILIES:
        additions.extend(make_quartet(family, 3, existing_fourth_spec(family),
                                     len(additions) // 4 % 4))
    for family in extension.FAMILIES:
        for variant in range(4):
            additions.extend(make_quartet(family, variant,
                                         extension.scenario_spec(family, variant),
                                         len(additions) // 4 % 4))
    cases.extend(additions)
    validate_cases(cases)
    return cases


def validate_cases(cases):
    if len(cases) != 192 or len({row["case_id"] for row in cases}) != 192:
        raise ValueError("Exactly_192_unique_cases_required")
    by_id = {row["case_id"]: row for row in cases}
    if any(by_id.get(old["case_id"]) != old for old in load_v1_cases()):
        raise ValueError("Existing_96_v1_row_dictionaries_must_be_preserved_exactly")
    if Counter(row["correct_answer"] for row in cases) != dict.fromkeys("ABCD", 48):
        raise ValueError("Balanced_48_gold_labels_per_option_required")
    if Counter(row["family"] for row in cases) != dict.fromkeys(FAMILIES, 16):
        raise ValueError("Exactly_16_cases_per_family_required")
    for condition in CONDITIONS:
        subset = [row for row in cases if row["condition"] == condition]
        if len(subset) != 48 or len({row["question"] for row in subset}) != 48:
            raise ValueError("48_distinct_questions_per_condition_required")
    groups = defaultdict(dict)
    for row in cases:
        if (row["split_role"], row["language"], row["screening_status"]) != (
                "development", "ko", "unvalidated_candidate"):
            raise ValueError("Unvalidated_Korean_development_candidates_only")
        family = row["family"]
        if row["oracle"]["kind"] != family:
            raise ValueError("Oracle_kind_must_match_family")
        if row["template_group_id"] != family + "_rule_v1":
            raise ValueError("Template_rule_group_must_remain_shared")
        if row["pair_id"] != row["scenario_id"]:
            raise ValueError("One_pair_group_per_scenario_required")
        options = row["options"]
        if set(options) != set("ABCD") or len(set(options.values())) != 4:
            raise ValueError("Four_distinct_options_required")
        if options[row["correct_answer"]] != oracle_answer(row["oracle"]):
            raise ValueError("Independent_oracle_gold_mismatch")
        if row["correct_answer"] == row["lure_answer"]:
            raise ValueError("Lure_must_always_be_incorrect")
        if row["shortcut_is_correct"] != (row["correct_answer"] == row["shortcut_answer"]):
            raise ValueError("Shortcut_correctness_mismatch")
        if options[row["shortcut_answer"]] != heuristic_answer(row["oracle"]):
            raise ValueError("Shortcut_must_match_current_input_heuristic")
        question, facts, query = render(row["oracle"], row["condition"].endswith("clean"))
        if (row["question"], row["atomic_facts"], row["decisive_evidence"]["query"]) != (
                question, facts, query):
            raise ValueError("Question_facts_and_query_must_match_symbolic_oracle")
        if any(marker in question for marker in
               ("case_id", "counterfactual", "正答", "정답:", "함정 유형", "A:", "B:")):
            raise ValueError("No_research_metadata_in_question")
        groups[row["scenario_id"]][row["condition"]] = row
    if len(groups) != 48:
        raise ValueError("Exactly_48_scenario_worlds_required")
    for group in groups.values():
        if set(group) != set(CONDITIONS):
            raise ValueError("Four_conditions_per_scenario_required")
        trap, clean, cf, cf_clean = (group[condition] for condition in CONDITIONS)
        if any(row["options"] != trap["options"] for row in group.values()):
            raise ValueError("Options_must_remain_fixed_within_quartet")
        if any(row["shortcut_answer"] != trap["shortcut_answer"] for row in group.values()):
            raise ValueError("Original_shortcut_must_remain_fixed")
        for prose, listed in ((trap, clean), (cf, cf_clean)):
            if (prose["oracle"], prose["atomic_facts"], prose["correct_answer"]) != (
                    listed["oracle"], listed["atomic_facts"], listed["correct_answer"]):
                raise ValueError("Clean_cannot_change_facts_order_query_or_answer")
        edits = _edits(trap["oracle"], cf["oracle"])
        if len(edits) != 1:
            raise ValueError("Exactly_one_decisive_fact_or_query_edit_required")
        if any(row["decisive_evidence"]["counterfactual_edit"] != edits[0]
               for row in group.values()):
            raise ValueError("Counterfactual_evidence_must_match_actual_edit")
        if trap["family"] == "belief_bias":
            left, right = trap["oracle"]["facts"]["rules"], cf["oracle"]["facts"]["rules"]
            if sum(a != b for a, b in zip(left, right, strict=True)) != 1:
                raise ValueError("Only_one_categorical_rule_may_change")
        if cf["correct_answer"] != trap["shortcut_answer"]:
            raise ValueError("Counterfactual_gold_must_equal_original_shortcut")
        if cf["lure_answer"] != trap["correct_answer"]:
            raise ValueError("Counterfactual_lure_must_be_former_gold")


def participant_exports(cases):
    by_family = defaultdict(lambda: defaultdict(dict))
    for case in cases:
        by_family[case["family"]][case["scenario_id"]][case["condition"]] = case
    artifacts, private = {}, []
    for form_index in range(16):
        participant_rows = []
        for family_index, family in enumerate(FAMILIES):
            worlds = sorted(by_family[family])
            world_index = (form_index // 4 + family_index) % 4
            condition = CONDITIONS[(form_index + family_index) % 4]
            case = by_family[family][worlds[world_index]][condition]
            item_id = hashlib.sha256(
                f"{DATASET_ID}|form{form_index + 1}|{case['case_id']}".encode()).hexdigest()[:16]
            participant_rows.append({"item_id": item_id, "question": case["question"],
                                     **case["options"], "response": ""})
            private.append({"form": f"form_{form_index + 1}", "item_id": item_id,
                            **{key: case[key] for key in (
                                "case_id", "scenario_id", "family", "condition",
                                "correct_answer", "lure_answer")}})
        participant_rows.sort(key=lambda row: row["item_id"])
        artifacts[f"participants/form_{form_index + 1}.csv"] = base.csv_bytes(
            participant_rows, ["item_id", "question", *"ABCD", "response"])
    if Counter(row["case_id"] for row in private) != Counter(row["case_id"] for row in cases):
        raise ValueError("Every_scenario_condition_must_appear_on_exactly_one_form")
    if len({row["item_id"] for row in private}) != 192:
        raise ValueError("Opaque_item_ids_must_be_unique")
    for form in {row["form"] for row in private}:
        rows = [row for row in private if row["form"] == form]
        if len(rows) != 12 or len({row["family"] for row in rows}) != 12:
            raise ValueError("One_item_per_family_per_form_required")
        if Counter(row["condition"] for row in rows) != dict.fromkeys(CONDITIONS, 3):
            raise ValueError("Three_items_per_condition_per_form_required")
    artifacts["private_key.csv"] = base.csv_bytes(
        private, ["form", "item_id", "case_id", "scenario_id", "family", "condition",
                  "correct_answer", "lure_answer"])
    return artifacts


def build_artifacts():
    cases = build_cases()
    artifacts = {}
    for pack, families in PACKS.items():
        rows = [row for row in cases if row["family"] in families]
        artifacts[pack + ".json"] = base.json_bytes({
            "dataset_id": DATASET_ID + "_" + pack, "schema_version": 2,
            "screening_status": "unvalidated_candidate", "split_role": "development",
            "language": "ko", "n_cases": len(rows), "n_scenarios": len(rows) // 4,
            "n_template_rule_groups": len(families),
            "scope": "Template instances; no human or model screening; no sealed holdout.",
            "cases": rows,
        })
    example_fields = ["case_id", "scenario_id", "template_group_id", "family", "condition",
                      "split_role", "question", *"ABCD", "correct_answer", "lure_answer",
                      "shortcut_answer", "shortcut_is_correct", "rationale"]
    examples = [{**{key: row[key] for key in example_fields if key not in "ABCD"},
                 **row["options"]} for row in cases]
    artifacts["examples.csv"] = base.csv_bytes(examples, example_fields)
    artifacts.update(participant_exports(cases))
    artifacts["manifest.json"] = base.json_bytes({
        "dataset_id": DATASET_ID, "schema_version": 2, "language": "ko",
        "screening_status": "unvalidated_candidate", "n_cases": 192,
        "n_scenario_worlds": 48, "n_template_rule_groups": 12,
        "reused_v1_rows_unchanged": 96, "new_rows": 96,
        "v1_regenerated_pack_sha256": {f"{pack}.json": hashlib.sha256(
            data).hexdigest() for name, data in base.build_artifacts().items()
            for pack in base.PACKS if name == f"{pack}.json"},
        "pack_case_counts": {pack: sum(row["family"] in families for row in cases)
                             for pack, families in PACKS.items()},
        "condition_counts": dict(Counter(row["condition"] for row in cases)),
        "correct_answer_counts": dict(sorted(Counter(
            row["correct_answer"] for row in cases).items())),
        "split_counts": {"development": 192}, "participant_forms": 16, "rows_per_form": 12,
        "participant_coverage": "Each of the 48 worlds x four conditions appears exactly once.",
        "limitations": [
            "All 192 rows are unvalidated development candidates, not observed trap successes.",
            "The 48 worlds instantiate twelve named template rule groups, not 48 mechanisms.",
            "V2 includes all 96 v1 rows unchanged; combining v1 and v2 double-counts those rows.",
            ("Family names describe hypotheses; belief-bias shares implication logic with "
             "conditional-direction and is not an established human bias effect."),
            "Clean changes only fact separators into a list; accuracy improvement is not assured.",
            ("Sixteen short forms counterbalance candidate assignments; this does not establish "
             "human validity or provide independent participant replications."),
            "Give each participant one form; private_key.csv and examples.csv are researcher-only.",
        ],
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in sorted(artifacts.items())},
    })
    return artifacts


def write_or_check(output, *, check=False):
    artifacts = build_artifacts()
    output = Path(output)
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if check:
        if actual != set(artifacts):
            raise ValueError("Artifact_file_set_mismatch")
        for name, expected in artifacts.items():
            if (output / name).read_bytes() != expected:
                raise ValueError(f"Artifact_bytes_mismatch: {name}")
    else:
        if actual - set(artifacts):
            raise ValueError("Unexpected_existing_files_in_output")
        if output.resolve() == base.DEFAULT_OUTPUT.resolve():
            raise ValueError("V2_must_never_overwrite_v1")
        for name, data in artifacts.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Read-only exact regeneration check")
    args = parser.parse_args()
    write_or_check(args.output, check=args.check)
    action = "Verified" if args.check else "Built"
    print(f"{action} 192 rows / 48 worlds / 12 rule groups: {args.output}")


if __name__ == "__main__":
    main()

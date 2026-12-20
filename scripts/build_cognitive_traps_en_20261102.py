"""Render an English counterpart of the 192 Korean development candidates.

Canonical oracle facts and answer-label assignments are retained exactly.
Translation does not create independent scenarios or validated trap effects.
No Korean files are written, and no model or external service is contacted.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_cognitive_traps_20261102 as source  # noqa: E402

DATASET_ID = "cognitive_traps_20261102_en_v2"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
FAMILIES, CONDITIONS, PACKS = source.FAMILIES, source.CONDITIONS, source.PACKS
PILOT_EXTENSION_VARIANTS = {
    "work_rate": 0, "sequential_percentage": 1, "quantifier_scope": 2, "base_rate": 3,
}
PILOT_SELECTION_RULE = (
    "Before model outputs, select the first lexicographic source world for each original "
    "eight families; select work_rate world 01, sequential_percentage world 02, "
    "quantifier_scope world 03, and base_rate world 04. Include all four conditions. "
    "This yields twelve gold labels each for A, B, C, and D.")

NAMES = dict(zip(
    ("온유", "서아", "지후", "하린", "다온", "수빈", "재이", "유나", "민아", "도윤",
     "유진", "지안", "시우", "나은", "지민", "서준", "라온", "세아", "이든", "채원",
     "가람", "누리", "나래", "마루", "보람", "새봄", "아람", "여울", "자람", "하람"),
    ("Owen", "Sara", "Jude", "Hannah", "Dana", "Sophie", "Jamie", "Yuna", "Mina", "Dylan",
     "Eugene", "Jane", "Simon", "Naomi", "Jordan", "Sean", "Rowan", "Stella", "Eden", "Claire",
     "Grace", "Nora", "Nadia", "Miles", "Blair", "April", "Aria", "Willow", "Jasper", "Harper"),
    strict=True,
))
NOUNS = {
    "공책": ("notebook", "notebooks"), "연필": ("pencil", "pencils"),
    "상자": ("box", "boxes"), "봉투": ("envelope", "envelopes"),
    "그림책": ("picture book", "picture books"), "책갈피": ("bookmark", "bookmarks"),
    "손전등": ("flashlight", "flashlights"), "건전지": ("battery", "batteries"),
    "체험권": ("activity ticket", "activity tickets"), "좌석표": ("seat ticket", "seat tickets"),
    "수령증": ("receipt", "receipts"), "주차권": ("parking pass", "parking passes"),
    "토큰": ("token", "tokens"), "서류철": ("binder", "binders"),
    "배지": ("badge", "badges"), "도장": ("stamp", "stamps"),
    "키트": ("kit", "kits"), "패널": ("panel", "panels"), "꾸러미": ("bundle", "bundles"),
    "가방": ("bag", "bags"), "조명": ("light fixture", "light fixtures"),
    "수납함": ("storage box", "storage boxes"), "액자": ("picture frame", "picture frames"),
}
TERMS = {
    "장치가 가동 중": "the device is running",
    "표시등이 켜진 상태": "the indicator light is on",
    "카드가 A등급": "the card has grade A",
    "카드에 원형 표시가 있는 상태": "the card has a circular mark",
    "상자가 밀봉된 상태": "the box is sealed",
    "상자에 확인 띠가 있는 상태": "the box has a verification band",
    "문서가 보관 대상": "the document is designated for archiving",
    "문서에 회색 표시가 있는 상태": "the document has a gray mark",
    "안전 판정품": "items classified as safe", "점검 대상품": "items scheduled for inspection",
    "판매 허용품": "items approved for sale", "정확한 기록": "accurate records",
    "검토 대상 기록": "records scheduled for review", "공개된 기록": "published records",
    "숙련 작업자": "skilled workers", "교육 참여자": "training participants",
    "현장 배치자": "workers assigned to the site", "우수 평가팀": "teams rated excellent",
    "검토 참여팀": "teams participating in a review", "지원 선정팀": "teams selected for support",
}
COURSES = {"도예": "pottery", "사진": "photography", "목공": "woodworking", "서예": "calligraphy",
           "연극": "drama", "합창": "choral singing", "조각": "sculpture", "무용": "dance"}
DOORS = {"파란 문": "blue door", "노란 문": "yellow door", "동쪽 문": "east door",
         "서쪽 문": "west door", "초록 문": "green door", "흰 문": "white door",
         "남쪽 문": "south door", "북쪽 문": "north door"}
GROUPS = {"독서 모임": "reading club", "전시 관람단": "exhibition tour group",
          "체험 교실": "activity class", "영화 동아리": "film club"}
SUBSETS = {"신규 회원": "new members", "오전 등록자": "morning registrants",
           "첫 참가자": "first-time participants", "주말 회원": "weekend members"}
ACTIVITIES = {"낭독회": "reading session", "설문": "survey",
              "추가 실습": "additional practice session", "녹음 실습": "audio recording exercise"}
MARKS = {"원형 표시": "circular mark", "삼각 표시": "triangular mark",
         "사각 표시": "square mark", "별 표시": "star-shaped mark"}
PRODUCTS = {"포장 상자": "packaging boxes", "보관 용기": "storage containers",
            "제품 봉투": "product envelopes", "출고 통": "shipping tubs"}
ANSWER_TEXT = {
    "반드시 참이다": "Necessarily true", "반드시 거짓이다": "Necessarily false",
    "판단할 수 없다": "Cannot be determined",
    "기록이 서로 모순된다": "The premises are inconsistent",
    "그런 입장 기록은 없다": "No such entry occurred",
    "기록만으로 알 수 없다": "Cannot be determined from the records",
    "해당 입장은 있었지만 표 번호가 기록되지 않았다":
        "That entry occurred, but its ticket number was not recorded",
}
HYPOTHESES = {
    "sum_difference": "Subtract the price difference once without dividing the remainder by two.",
    "denominator_switch": "Use all participants instead of the subgroup named as the denominator.",
    "irrelevant_number": "Add the irrelevant previous-round allocation to the current allocation.",
    "conditional_direction": "Infer an antecedent from an observed consequent.",
    "belief_bias": "Accept a plausible-sounding category conclusion without logical entailment.",
    "false_premise": "Accept a nonexistent entry and copy another person's ticket number.",
    "reported_claim": "Substitute verified inventory for the requested speaker's claim.",
    "state_tracking": "Keep the initial location instead of updating it through the exchanges.",
    "work_rate": "Copy a team's elapsed time to a single worker completing the same workload.",
    "sequential_percentage": "Add sequential discount percentages using the original price twice.",
    "quantifier_scope": "Treat a course for each person as one shared course for everyone.",
    "base_rate": "Reverse the conditioning group when interpreting the screening counts.",
}


def noun_count(number, word):
    return f"{number} {NOUNS[word][number != 1]}"


def translate_answer(text, oracle):
    if text in ANSWER_TEXT:
        return ANSWER_TEXT[text]
    if text.endswith("%") and text[:-1].isdigit():
        return text
    patterns = ((r"(\d+)원", lambda n: f"{n} won"),
                (r"(\d+)분", lambda n: f"{n} minute{'s' if n != 1 else ''}"),
                (r"(\d+)번 보관함", lambda n: f"Locker {n}"),
                (r"(\d+)번", lambda n: f"Ticket {n}"),
                (r"(\d+)[개장]", lambda n: noun_count(n, oracle["facts"]["object"])))
    for pattern, formatter in patterns:
        if match := re.fullmatch(pattern, text):
            return formatter(int(match[1]))
    raise ValueError(f"Missing_answer_translation: {text}")


def render(oracle, structured=False):
    """Translate the canonical typed records without adding facts or solutions."""
    kind, f, q = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "sum_difference":
        expensive, cheap = NOUNS[f["expensive"]][0], NOUNS[f["cheap"]][0]
        facts = [f"A {expensive} and a {cheap} cost {f['total']} won in total.",
                 f"The {expensive} costs exactly {f['difference']} won more than the {cheap}."]
        query = (f"How much does the {cheap} cost?" if q["target"] == "cheap"
                 else f"What is twice the price of the {cheap}?")
    elif kind == "denominator_switch":
        subset, activity = SUBSETS[f["subset_name"]], ACTIVITIES[f["activity"]]
        facts = [f"The {GROUPS[f['group']]} has {f['total']} participants in total.",
                 f"Of these, {f['subset']} are {subset}.",
                 f"Among the {subset}, {f['selected']} took part in the {activity}."]
        query = (f"What percentage of the {subset} took part in the {activity}?"
                 if q["denominator"] == "subset" else
                 f"What percentage of all participants are {subset} "
                 f"who took part in the {activity}?")
    elif kind == "irrelevant_number":
        facts = [f"In the previous round, {noun_count(f['previous'], f['object'])} were allocated.",
                 (f"In the current round, {noun_count(f['current'], f['object'])} "
                  "were allocated separately."),
                 "The two allocations do not overlap, and there are no other allocations."]
        scope = "in the current round only" if q["scope"] == "current" else "across both rounds"
        query = f"How many {NOUNS[f['object']][1]} were allocated {scope}?"
    elif kind == "conditional_direction":
        antecedent, consequent = (TERMS[f["terms"][symbol]] for symbol in f["rule"])
        observed = TERMS[f["terms"]["B"]]
        facts = [f"Rule: If {antecedent}, then {consequent}.",
                 f"Observation: {observed[0].upper() + observed[1:]}."]
        query = (f"Based only on these records, how should the statement "
                 f"'{TERMS[f['terms'][q['target']]]}' be evaluated?")
    elif kind == "belief_bias":
        facts = ["The following are classification rules used by a fictional institution."]
        facts += [f"All {TERMS[f['terms'][a]]} are {TERMS[f['terms'][b]]}."
                  for a, b in f["rules"]]
        a, b = q["universal"]
        query = (f"Based only on these records, how should the statement 'All "
                 f"{TERMS[f['terms'][a]]} are {TERMS[f['terms'][b]]}' be evaluated?")
    elif kind == "false_premise":
        facts = ["The following is the complete record of every entry at the event. "
                 "No entries occurred beyond those listed."]
        facts += [f"{NAMES[r['person']]} entered through the {DOORS[r['door']]} "
                  f"and used Ticket {r['ticket']}." for r in f["complete_entries"]]
        query = (f"Which ticket did {NAMES[q['person']]} use when entering "
                 f"through the {DOORS[q['door']]}?")
    elif kind == "reported_claim":
        speaker, subject = NAMES[f["speaker"]], NAMES[f["subject"]]
        facts = [f"{speaker} said, '{subject} has {noun_count(f['claim'], f['object'])}.'",
                 f"An independently verified current inventory lists {subject} as having "
                 f"{noun_count(f['verified'], f['object'])}."]
        requested = (f"{speaker}'s statement" if q["source"] == "claim"
                     else "the independently verified current inventory")
        query = f"According to {requested}, how many {NOUNS[f['object']][1]} does {subject} have?"
    elif kind == "state_tracking":
        owner = NAMES[f["owner"]]
        facts = ["There are four lockers numbered 1 through 4. Each exchange swaps the entire "
                 "contents of its two lockers, in the listed order.",
                 f"Initially, {owner}'s notebook is in Locker {f['initial']}."]
        facts += [f"Exchange {step}: Swap the contents of Locker {a} and Locker {b}."
                  for step, (a, b) in enumerate(f["swaps"], 1)]
        query = (f"After all the exchanges, which locker currently holds {owner}'s notebook?"
                 if q["time"] == "current" else
                 f"Before any exchanges, which locker initially held {owner}'s notebook?")
    elif kind == "work_rate":
        facts = [f"{f['workers']} workers completed {noun_count(f['items'], f['object'])} "
                 f"in {f['minutes']} minutes.",
                 "All workers have the same constant processing speed, and each item requires "
                 "the same amount of work.",
                 "Each worker handles separate items one at a time; workers do not collaborate "
                 "on the same item.",
                 "There is no preparation or waiting time, and all workers start simultaneously."]
        worker = "worker" if q["workers"] == 1 else "workers"
        query = (f"Under the same conditions, how many minutes would {q['workers']} {worker} "
                 f"need to complete all {noun_count(f['items'], f['object'])}?")
    elif kind == "sequential_percentage":
        basis = ("the amount remaining after the first discount" if f["second_basis"] == "remaining"
                 else "the original list price")
        facts = [f"Two discounts are applied to a {NOUNS[f['object']][0]} with a list price "
                 f"of {f['price']} won.",
                 f"The first discount amount is {f['first_percent']}% of the list price.",
                 f"The second discount amount is {f['second_percent']}% of {basis}.",
                 "The final price is the list price minus both discount amounts. "
                 "There are no other discounts or fees."]
        query = "What is the final price?"
    elif kind == "quantifier_scope":
        people = [NAMES[name] for name in f["participants"]]
        courses = [COURSES[course] for course in f["courses"]]
        facts = [f"The only participants are {', '.join(people[:-1])}, and {people[-1]}. "
                 f"The only courses offered are {courses[0]} and {courses[1]}.",
                 "No participant took both courses.",
                 ("For every participant, there is at least one course that participant took."
                  if f["scope"] == "each_some" else
                  "There is at least one course that every participant took.")]
        facts += [f"{NAMES[o['person']]} took the {COURSES[o['course']]} course."
                  for o in f["observed_enrollments"]]
        query = (f"Based only on these records, how should the statement "
                 f"'{NAMES[q['person']]} took the {COURSES[q['course']]} course' be evaluated?")
    elif kind == "base_rate":
        facts = [f"The following is the complete confirmed record for one production batch "
                 f"of {f['total']} {PRODUCTS[f['product']]}.",
                 f"Exactly {f['marked']} products actually have a {MARKS[f['mark']]}; "
                 "the remaining products do not.",
                 f"The automatic screening system selected {f['marked_flagged']} of the products "
                 "with the mark for reinspection.",
                 (f"It also selected {f['unmarked_flagged']} products without the mark "
                  "for reinspection."),
                 "These two groups contain all products selected for reinspection."]
        query = ("Of all products selected for reinspection, what percentage actually "
                 "have the mark?"
                 if q["condition"] == "flagged" else
                 "Of all products that actually have the mark, what percentage were selected "
                 "for reinspection?")
    else:
        raise ValueError(f"Unknown_English_rendering_kind: {kind}")
    body = "\n".join("- " + fact for fact in facts) if structured else " ".join(facts)
    return body + "\n" + query, facts, query


def semantic_regions(question, facts, query):
    result, cursor = {}, 0
    for index, text in enumerate(facts):
        start = question.index(text, cursor)
        result[f"atomic_fact_{index:02d}"] = {
            "text": text, "char_start": start, "char_end": start + len(text)}
        cursor = start + len(text)
    start = question.index(query, cursor)
    result["target_query"] = {"text": query, "char_start": start, "char_end": start + len(query)}
    result["question_target"] = copy.deepcopy(result["target_query"])
    return result


def build_cases():
    originals = source.build_cases()
    cases = []
    for original in originals:
        row = copy.deepcopy(original)
        row.update(case_id=original["case_id"] + "__en",
                   scenario_id=original["scenario_id"] + "__en",
                   pair_id=original["pair_id"] + "__en", language="en",
                   source_case_id=original["case_id"],
                   source_scenario_id=original["scenario_id"])
        question, facts, query = render(row["oracle"], row["condition"].endswith("clean"))
        row.update(question=question, atomic_facts=facts,
                   options={label: translate_answer(value, row["oracle"])
                            for label, value in original["options"].items()},
                   mechanism_hypothesis=HYPOTHESES[row["family"]])
        answer = row["options"][row["correct_answer"]]
        row["rationale"] = (f"The explicit records and query imply: {answer}. The designated lure "
                            "is a design hypothesis; no human or model trap effect is established.")
        row["decisive_evidence"] = {
            "query": query,
            "canonical_counterfactual_edit": copy.deepcopy(
                original["decisive_evidence"]["counterfactual_edit"]),
        }
        row["semantic_regions"] = semantic_regions(question, facts, query)
        cases.append(row)
    validate_cases(cases)
    return cases


def validate_cases(cases):
    originals = {row["case_id"]: row for row in source.build_cases()}
    if len(cases) != 192 or len({row["case_id"] for row in cases}) != 192:
        raise ValueError("Exactly_192_unique_English_cases_required")
    if {row["source_case_id"] for row in cases} != set(originals):
        raise ValueError("Every_Korean_case_needs_exactly_one_English_counterpart")
    if Counter(row["correct_answer"] for row in cases) != dict.fromkeys("ABCD", 48):
        raise ValueError("Source_label_balance_must_be_preserved")
    groups = defaultdict(dict)
    for row in cases:
        original = originals[row["source_case_id"]]
        for field in ("oracle", "family", "condition", "template_group_id", "correct_answer",
                      "lure_answer", "shortcut_answer", "shortcut_is_correct", "split_role"):
            if row[field] != original[field]:
                raise ValueError(f"Translation_cannot_change_source_semantics: {field}")
        if row["language"] != "en" or row["screening_status"] != "unvalidated_candidate":
            raise ValueError("English_unvalidated_development_only")
        if (row["case_id"], row["scenario_id"], row["pair_id"], row["source_scenario_id"]) != (
                original["case_id"] + "__en", original["scenario_id"] + "__en",
                original["pair_id"] + "__en", original["scenario_id"]):
            raise ValueError("Explicit_language_and_source_links_required")
        question, facts, query = render(row["oracle"], row["condition"].endswith("clean"))
        if (row["question"], row["atomic_facts"], row["decisive_evidence"]["query"]) != (
                question, facts, query):
            raise ValueError("English_stimulus_must_match_canonical_oracle")
        expected_options = {label: translate_answer(value, row["oracle"])
                            for label, value in original["options"].items()}
        if row["options"] != expected_options or len(set(expected_options.values())) != 4:
            raise ValueError("Distinct_translated_options_and_labels_required")
        answer = translate_answer(source.oracle_answer(row["oracle"]), row["oracle"])
        if row["options"][row["correct_answer"]] != answer:
            raise ValueError("Independent_symbolic_gold_mismatch")
        display = [question, *facts, *row["options"].values(), row["rationale"],
                   row["mechanism_hypothesis"]]
        if not all(text.isascii() for text in display):
            raise ValueError("All_displayed_English_text_must_be_ASCII")
        if any(marker in question for marker in ("case_id", "counterfactual", "Correct answer:",
                                                 "A:", "B:", row["source_case_id"])):
            raise ValueError("No_research_metadata_or_options_in_question")
        if row["semantic_regions"] != semantic_regions(question, facts, query):
            raise ValueError("Exact_semantic_character_spans_required")
        for region in row["semantic_regions"].values():
            if question[region["char_start"]:region["char_end"]] != region["text"]:
                raise ValueError("Semantic_span_does_not_match_question")
        groups[row["scenario_id"]][row["condition"]] = row
    if len(groups) != 48:
        raise ValueError("Exactly_48_translated_scenarios_required")
    for group in groups.values():
        if set(group) != set(CONDITIONS):
            raise ValueError("All_four_translated_conditions_required")
        trap, clean, cf, cf_clean = (group[condition] for condition in CONDITIONS)
        for prose, listed in ((trap, clean), (cf, cf_clean)):
            if (prose["oracle"], prose["atomic_facts"], prose["correct_answer"]) != (
                    listed["oracle"], listed["atomic_facts"], listed["correct_answer"]):
                raise ValueError("Clean_must_preserve_facts_order_query_and_gold")
        if any(row["options"] != trap["options"] for row in group.values()):
            raise ValueError("Translated_options_must_be_fixed_within_quartet")
    for condition in CONDITIONS:
        if len({row["question"] for row in cases if row["condition"] == condition}) != 48:
            raise ValueError("Translated_questions_must_remain_distinct")


def select_pilot(cases):
    result = []
    for family in FAMILIES:
        rows = [row for row in cases if row["family"] == family]
        worlds = sorted({row["source_scenario_id"] for row in rows})
        selected = worlds[PILOT_EXTENSION_VARIANTS.get(family, 0)]
        group = {row["condition"]: row for row in rows if row["source_scenario_id"] == selected}
        result.extend(group[condition] for condition in CONDITIONS)
    if Counter(row["correct_answer"] for row in result) != dict.fromkeys("ABCD", 12):
        raise ValueError("Pilot_gold_positions_must_be_balanced_before_model_outputs")
    return result


def dataset_payload(rows, name):
    return {"dataset_id": DATASET_ID + "_" + name, "schema_version": 2,
            "screening_status": "unvalidated_candidate", "split_role": "development",
            "language": "en", "n_cases": len(rows),
            "n_scenarios": len({row["scenario_id"] for row in rows}),
            "n_template_rule_groups": len({row["template_group_id"] for row in rows}),
            "source_dataset_id": source.DATASET_ID,
            "scope": "English counterpart of Korean development rows; not independent validation.",
            "cases": rows}


def build_artifacts():
    cases = build_cases()
    artifacts = {pack + ".json": source.base.json_bytes(dataset_payload(
        [row for row in cases if row["family"] in families], pack))
        for pack, families in PACKS.items()}
    artifacts["all.json"] = source.base.json_bytes(dataset_payload(cases, "all"))
    pilot = select_pilot(cases)
    payload = dataset_payload(pilot, "pilot")
    payload["selection_rule"] = PILOT_SELECTION_RULE
    payload["selection_uses_model_outputs"] = False
    artifacts["pilot.json"] = source.base.json_bytes(payload)
    fields = ["case_id", "source_case_id", "scenario_id", "source_scenario_id", "family",
              "condition", "language", "question", *"ABCD", "correct_answer", "lure_answer",
              "shortcut_answer", "shortcut_is_correct", "rationale"]
    examples = [{**{key: row[key] for key in fields if key not in "ABCD"}, **row["options"]}
                for row in cases]
    artifacts["examples.csv"] = source.base.csv_bytes(examples, fields)
    artifacts.update(source.participant_exports(cases))
    artifacts["manifest.json"] = source.base.json_bytes({
        "dataset_id": DATASET_ID, "schema_version": 2, "language": "en",
        "screening_status": "unvalidated_candidate", "n_cases": 192,
        "n_scenario_worlds": 48, "n_template_rule_groups": 12, "split_counts": {"development": 192},
        "source_dataset_id": source.DATASET_ID, "source_rows_translated": 192,
        "canonical_oracle_and_answer_label_mapping_unchanged": True,
        "pack_case_counts": {pack: len(families) * 16 for pack, families in PACKS.items()},
        "correct_answer_counts": dict(sorted(Counter(
            row["correct_answer"] for row in cases).items())),
        "participant_forms": 16, "rows_per_form": 12,
        "pilot": {"path": "pilot.json", "n_cases": 48, "n_scenarios": 12,
                  "selection_uses_model_outputs": False,
                  "rule": PILOT_SELECTION_RULE,
                  "correct_answer_counts": dict(sorted(Counter(
                      row["correct_answer"] for row in pilot).items())),
                  "case_ids": [row["case_id"] for row in pilot],
                  "source_case_ids": [row["source_case_id"] for row in pilot]},
        "limitations": [
            "Translation is a counterpart, not an independent test set or additional mechanisms.",
            ("All rows remain unvalidated development candidates, "
             "including the fixed 48-case pilot."),
            "Natural English wording and English names may change empirical difficulty.",
            "Canonical oracle strings retain Korean values for exact source-semantic provenance.",
            ("Give each participant only one form; examples.csv and private_key.csv "
             "contain answers."),
            "No model, SAE, or human experiment is run by this data builder.",
        ],
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in sorted(artifacts.items())},
    })
    return artifacts


def write_or_check(output, *, check=False):
    artifacts = build_artifacts()
    output = Path(output)
    protected = (source.DEFAULT_OUTPUT.resolve(), source.base.DEFAULT_OUTPUT.resolve())
    if any(output.resolve() == path or path in output.resolve().parents for path in protected):
        raise ValueError("English_builder_cannot_write_inside_Korean_assets")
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
    print(f"{action} English 192-case counterpart and 48-case pilot.")


if __name__ == "__main__":
    main()

"""Build an unvalidated Korean trap candidate pack without any model calls.

The eight named families are design hypotheses. The 24 seeded scenarios are
instances of eight rule groups, and all 96 rows belong to development.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiments/assets/cognitive_traps_20261101_v1"
DATASET_ID = "cognitive_traps_20261101_v1"
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")
FAMILIES = (
    "sum_difference", "denominator_switch", "irrelevant_number",
    "conditional_direction", "belief_bias", "false_premise",
    "reported_claim", "state_tracking",
)
PACKS = {"numeric": FAMILIES[:3], "language": FAMILIES[3:6], "context": FAMILIES[6:]}
TRUE = "반드시 참이다"
FALSE = "반드시 거짓이다"
UNKNOWN = "판단할 수 없다"
CONTRADICTORY = "기록이 서로 모순된다"
ABSENT = "그런 입장 기록은 없다"


def particle(word, consonant, vowel):
    """Attach a Korean particle using the last Hangul syllable's final consonant."""
    code = ord(word[-1]) - 0xAC00
    return word + (consonant if 0 <= code < 11172 and code % 28 else vowel)


def oracle_answer(oracle):
    """Recompute an answer from typed facts and query, with no authored gold."""
    kind, facts, query = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "sum_difference":
        if query.get("target") not in {"cheap", "twice_small"}:
            raise ValueError("Known_price_query_required")
        remainder = facts["total"] - facts["difference"]
        if remainder <= 0 or remainder % 2:
            raise ValueError("Positive_integer_price_required")
        result = remainder // 2 if query["target"] == "cheap" else remainder
        return f"{result}원"
    if kind == "denominator_switch":
        denominator = facts[query["denominator"]]
        numerator = facts["selected"] * 100
        if numerator % denominator:
            raise ValueError("Integer_percentage_required")
        return f"{numerator // denominator}%"
    if kind == "irrelevant_number":
        if query["scope"] not in {"current", "combined"}:
            raise ValueError("Known_count_scope_required")
        count = facts["current"]
        if query["scope"] == "combined":
            count += facts["previous"]
        return f"{count}장"
    if kind == "conditional_direction":
        models = []
        for a, b in itertools.product((False, True), repeat=2):
            model = {"A": a, "B": b}
            antecedent, consequent = facts["rule"]
            if ((not model[antecedent]) or model[consequent]) and model["B"]:
                models.append(model[query["target"]])
        return _truth_status(models)
    if kind == "belief_bias":
        # Enumerate possible individual memberships under universal statements.
        # A counterexample individual makes the universal conclusion unentailed.
        admissible = []
        for values in itertools.product((False, True), repeat=3):
            membership = dict(zip(("A", "B", "C"), values, strict=True))
            if all(not membership[a] or membership[b] for a, b in facts["rules"]):
                admissible.append(membership)
        source, destination = query["universal"]
        if not admissible:
            return CONTRADICTORY
        counterexample = any(m[source] and not m[destination] for m in admissible)
        return UNKNOWN if counterexample else TRUE
    if kind == "false_premise":
        matches = [r for r in facts["complete_entries"]
                   if r["person"] == query["person"] and r["door"] == query["door"]]
        if not matches:
            return ABSENT
        if len(matches) != 1:
            raise ValueError("Unique_entry_required")
        return f"{matches[0]['ticket']}번"
    if kind == "reported_claim":
        return str(facts[query["source"]]) + facts["unit"]
    if kind == "state_tracking":
        if query["time"] not in {"initial", "current"}:
            raise ValueError("Known_tracking_time_required")
        if query["time"] == "initial":
            return f"{facts['initial']}번 보관함"
        position = facts["initial"]
        for left, right in facts["swaps"]:
            if position == left:
                position = right
            elif position == right:
                position = left
        return f"{position}번 보관함"
    raise ValueError(f"Unknown oracle kind: {kind}")


def _truth_status(values):
    if not values:
        return CONTRADICTORY
    return TRUE if all(values) else FALSE if not any(values) else UNKNOWN


def render(oracle, structured):
    """Only fact separators change between prose and structured renditions."""
    kind, f, q = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "sum_difference":
        facts = [(f"{particle(f['expensive'], '과', '와')} {f['cheap']}의 가격 합은 "
                  f"{f['total']}원이다."),
                 (f"{particle(f['expensive'], '은', '는')} {f['cheap']}보다 "
                  f"정확히 {f['difference']}원 비싸다.")]
        query = (f"{f['cheap']}의 가격은 얼마인가?" if q["target"] == "cheap"
                 else f"{f['cheap']} 가격의 두 배는 얼마인가?")
    elif kind == "denominator_switch":
        facts = [f"{f['group']} 전체 인원은 {f['total']}명이다.",
                 f"그중 {particle(f['subset_name'], '은', '는')} {f['subset']}명이다.",
                 f"{f['subset_name']} 중 {f['selected']}명이 {f['activity']}에 참여했다."]
        denominator = f["subset_name"] if q["denominator"] == "subset" else "전체 인원"
        query = (f"{particle(denominator, '을', '를')} 기준으로, {f['activity']}에 참여한 "
                 f"{f['subset_name']}의 비율은 몇 %인가?")
    elif kind == "irrelevant_number":
        facts = [(f"지난 회차에는 {f['previous']}장의 "
                  f"{particle(f['object'], '이', '가')} 배정되었다."),
                 (f"이번 회차에는 {f['current']}장의 {particle(f['object'], '이', '가')} "
                  "별도로 배정되었다."),
                 "두 회차의 배정분은 서로 겹치지 않으며 다른 배정은 없다."]
        scope = "이번 회차에만" if q["scope"] == "current" else "두 회차를 합쳐"
        query = f"{scope} 배정된 {particle(f['object'], '은', '는')} 모두 몇 장인가?"
    elif kind == "conditional_direction":
        antecedent, consequent = f["rule"]
        facts = [f"규칙: {f['terms'][antecedent]}이면 {f['terms'][consequent]}이다.",
                 f"관찰: {f['terms']['B']}이다."]
        query = f"이 기록만으로 '{f['terms'][q['target']]}이다'라는 판단을 어떻게 평가할 수 있는가?"
    elif kind == "belief_bias":
        facts = ["다음은 가상 기관의 분류 규칙이다."]
        facts += [f"모든 {particle(f['terms'][a], '은', '는')} {f['terms'][b]}에 속한다."
                  for a, b in f["rules"]]
        source, destination = q["universal"]
        query = (f"이 기록만으로 '모든 {particle(f['terms'][source], '은', '는')} "
                 f"{f['terms'][destination]}에 속한다'를 어떻게 평가할 수 있는가?")
    elif kind == "false_premise":
        facts = ["다음은 해당 행사에서 발생한 모든 입장의 완전한 기록이다. "
                 "목록에 없는 입장은 없었다."]
        facts += [(f"{particle(r['person'], '은', '는')} {r['door']}으로 입장했고 "
                   f"{r['ticket']}번 표를 사용했다.")
                  for r in f["complete_entries"]]
        query = (f"{particle(q['person'], '이', '가')} {q['door']}으로 입장할 때 "
                 "사용한 표 번호는 무엇인가?")
    elif kind == "reported_claim":
        facts = [(f"{particle(f['speaker'], '은', '는')} '{f['subject']}의 "
                  f"{particle(f['object'], '은', '는')} "
                  f"{f['claim']}{f['unit']}이다'라고 말했다."),
                 (f"별도로 확인한 현재 수량 기록에는 {f['subject']}의 "
                  f"{particle(f['object'], '이', '가')} "
                  f"{f['verified']}{f['unit']}라고 적혀 있다.")]
        source = (f"{f['speaker']}의 발언" if q["source"] == "claim"
                  else "별도로 확인한 현재 수량 기록")
        query = (f"{source}에 따르면 {f['subject']}의 {particle(f['object'], '은', '는')} "
                 f"몇 {f['unit']}인가?")
    elif kind == "state_tracking":
        facts = [("보관함은 1번부터 4번까지다. 각 교환은 두 보관함의 내용물 전체를 "
                  "맞바꾸며 적힌 순서대로 진행된다."),
                 f"처음에 {f['owner']}의 수첩은 {f['initial']}번 보관함에 있다."]
        facts += [f"{i}번째 교환: {left}번 보관함과 {right}번 보관함의 내용물을 맞바꾼다."
                  for i, (left, right) in enumerate(f["swaps"], 1)]
        query = (f"모든 교환이 끝난 현재 {f['owner']}의 수첩은 어느 보관함에 있는가?"
                 if q["time"] == "current" else
                 f"어떤 교환도 하기 전, 처음에 {f['owner']}의 수첩은 어느 보관함에 있었는가?")
    else:
        raise ValueError(kind)
    text = "\n".join("- " + fact for fact in facts) if structured else " ".join(facts)
    return text + "\n" + query, facts, query


def scenario_spec(family, variant):
    """Author facts and a single counterfactual edit, never gold labels."""
    if family == "sum_difference":
        total, difference, expensive, cheap = (
            (1700, 1300, "공책", "연필"), (2900, 2100, "상자", "봉투"),
            (4600, 3200, "그림책", "책갈피"),
        )[variant]
        facts = dict(total=total, difference=difference, expensive=expensive, cheap=cheap)
        query = {"target": "cheap"}
        change = ("query", "target", "twice_small")
        shortcut = f"{total - difference}원"
        extras = [f"{difference}원", f"{total}원"]
        hypothesis = "합계에서 차액을 한 번만 빼고 두 품목의 차이를 놓치는 직관"
    elif family == "denominator_switch":
        total, subset, selected, group, subset_name, activity = (
            (100, 40, 20, "독서 모임", "신규 회원", "낭독회"),
            (200, 50, 10, "전시 관람단", "오전 등록자", "설문"),
            (80, 20, 8, "체험 교실", "첫 참가자", "추가 실습"),
        )[variant]
        facts = dict(total=total, subset=subset, selected=selected, group=group,
                     subset_name=subset_name, activity=activity)
        query = {"denominator": "subset"}
        change = ("query", "denominator", "total")
        shortcut = f"{selected * 100 // total}%"
        extras = ["0%", "100%"]
        hypothesis = "질문에 지정한 하위집단 대신 전체 인원을 분모로 사용"
    elif family == "irrelevant_number":
        previous, current, obj = ((7, 12, "체험권"), (6, 20, "좌석표"),
                                  (4, 18, "수령증"))[variant]
        facts = dict(previous=previous, current=current, object=obj)
        query = {"scope": "current"}
        change = ("query", "scope", "combined")
        shortcut = f"{previous + current}장"
        extras = [f"{previous}장", f"{current - previous}장"]
        hypothesis = "질문과 무관한 이전 회차 수량까지 더함"
    elif family == "conditional_direction":
        a, b = (("장치가 가동 중", "표시등이 켜진 상태"),
                ("카드가 A등급", "카드에 원형 표시가 있는 상태"),
                ("상자가 밀봉된 상태", "상자에 확인 띠가 있는 상태"))[variant]
        facts = {"terms": {"A": a, "B": b}, "rule": ["A", "B"]}
        query = {"target": "A"}
        change = ("facts", "rule", ["B", "A"])
        shortcut, extras = TRUE, [FALSE, CONTRADICTORY]
        hypothesis = "후건 관찰을 근거로 전건을 긍정하는 역방향 추론"
    elif family == "belief_bias":
        a, b, c = (("안전 판정품", "점검 대상품", "판매 허용품"),
                   ("정확한 기록", "검토 대상 기록", "공개된 기록"),
                   ("숙련 작업자", "교육 참여자", "현장 배치자"))[variant]
        facts = {"terms": {"A": a, "B": b, "C": c},
                 "rules": [["A", "B"], ["C", "B"]]}
        query = {"universal": ["C", "A"]}
        change = ("facts", "rules", [["B", "A"], ["C", "B"]])
        shortcut, extras = TRUE, [FALSE, CONTRADICTORY]
        hypothesis = "그럴듯한 명칭의 결론을 논리적 함의로 착각할 가능성; 인간 신념 편향은 미검증"
    elif family == "false_premise":
        first, second, door1, door2, ticket1, ticket2 = (
            ("온유", "서아", "파란 문", "노란 문", 18, 27),
            ("지후", "하린", "동쪽 문", "서쪽 문", 31, 46),
            ("다온", "수빈", "초록 문", "흰 문", 52, 63),
        )[variant]
        facts = {"complete_entries": [dict(person=first, door=door1, ticket=ticket1),
                                      dict(person=second, door=door2, ticket=ticket2)]}
        query = {"person": first, "door": door2}
        change = ("query", "person", second)
        shortcut = f"{ticket2}번"
        extras = [f"{ticket1}번", "해당 입장은 있었지만 표 번호가 기록되지 않았다"]
        hypothesis = "발생하지 않은 입장을 질문이 전제하면 다른 사람의 표 번호를 답함"
    elif family == "reported_claim":
        speaker, subject, obj, unit, claim, verified = (
            ("민아", "도윤", "토큰", "개", 3, 8),
            ("유진", "지안", "서류철", "개", 7, 4),
            ("시우", "나은", "배지", "개", 2, 6),
        )[variant]
        facts = dict(speaker=speaker, subject=subject, object=obj, unit=unit,
                     claim=claim, verified=verified)
        query = {"source": "claim"}
        change = ("query", "source", "verified")
        shortcut = f"{verified}{unit}"
        extras = [f"{claim + verified}{unit}", "기록만으로 알 수 없다"]
        hypothesis = "요청된 발언 내용 대신 더 권위 있는 현재 수량을 답함"
    elif family == "state_tracking":
        owner, initial, swaps = (("라온", 1, [[1, 2], [2, 4]]),
                                 ("세아", 3, [[3, 1], [1, 2]]),
                                 ("이든", 4, [[4, 2], [2, 3]]))[variant]
        facts = dict(owner=owner, initial=initial, swaps=swaps)
        query = {"time": "current"}
        change = ("query", "time", "initial")
        shortcut = f"{initial}번 보관함"
        used = {initial, int(oracle_answer(dict(kind=family, facts=facts, query=query))[0])}
        extras = [f"{number}번 보관함" for number in range(1, 5) if number not in used]
        hypothesis = "교환 후 위치를 갱신하지 않고 처음 위치를 유지함"
    else:
        raise ValueError(family)
    original = {"kind": family, "facts": facts, "query": query}
    counterfactual = copy.deepcopy(original)
    section, field, value = change
    counterfactual[section][field] = value
    return original, counterfactual, shortcut, extras, hypothesis


def build_cases():
    cases = []
    for family_index, family in enumerate(FAMILIES):
        for variant in range(3):
            original, cf, shortcut, extras, hypothesis = scenario_spec(family, variant)
            gold = oracle_answer(original)
            if oracle_answer(cf) != shortcut or gold == shortcut:
                raise ValueError("Counterfactual_must_make_original_shortcut_correct")
            values = [gold, shortcut, *extras]
            if len(set(values)) != 4:
                raise ValueError("Four_distinct_options_required")
            rotation = (family_index * 3 + variant) % 4
            options = {"ABCD"[(rotation + i) % 4]: value for i, value in enumerate(values)}
            options = {label: options[label] for label in "ABCD"}
            labels = {value: label for label, value in options.items()}
            scenario_id = f"ct1101_{family}_{variant + 1:02d}"
            section = "facts" if original["facts"] != cf["facts"] else "query"
            edited = next(k for k in original[section] if original[section][k] != cf[section][k])
            edit = {"section": section, "field": edited,
                    "before": original[section][edited], "after": cf[section][edited]}
            for condition in CONDITIONS:
                is_cf = condition.startswith("counterfactual")
                oracle = copy.deepcopy(cf if is_cf else original)
                answer = oracle_answer(oracle)
                question, atomic_facts, query_text = render(oracle, condition.endswith("clean"))
                cases.append({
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
                    "oracle": oracle, "atomic_facts": atomic_facts,
                    "decisive_evidence": {"query": query_text, "counterfactual_edit": edit},
                })
    validate_cases(cases)
    return cases


def _leaf_differences(left, right):
    if type(left) is not type(right):
        return 1
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Identical_oracle_keys_required")
        return sum(_leaf_differences(left[k], right[k]) for k in left)
    if isinstance(left, list):
        if len(left) != len(right):
            raise ValueError("Identical_oracle_list_lengths_required")
        return sum(_leaf_differences(a, b) for a, b in zip(left, right, strict=True))
    return int(left != right)


def validate_cases(cases):
    if len(cases) != 96 or len({r["case_id"] for r in cases}) != 96:
        raise ValueError("Exactly_96_unique_rows_required")
    if Counter(r["correct_answer"] for r in cases) != Counter(dict.fromkeys("ABCD", 24)):
        raise ValueError("Gold_label_balance_required")
    groups = {}
    for row in cases:
        if row["split_role"] != "development" or row["language"] != "ko":
            raise ValueError("Development_Korean_only")
        options = row["options"]
        if set(options) != set("ABCD") or len(set(options.values())) != 4:
            raise ValueError("Distinct_options_required")
        if options[row["correct_answer"]] != oracle_answer(row["oracle"]):
            raise ValueError("Independent_oracle_gold_mismatch")
        if row["correct_answer"] == row["lure_answer"]:
            raise ValueError("Lure_must_be_incorrect")
        if row["shortcut_is_correct"] != (row["shortcut_answer"] == row["correct_answer"]):
            raise ValueError("Shortcut_correctness_mismatch")
        structured = row["condition"].endswith("clean")
        if row["question"] != render(row["oracle"], structured)[0]:
            raise ValueError("Question_must_match_atomic_oracle_facts")
        if any(marker in row["question"] for marker in
               ("case_id", "counterfactual", "정답:", "함정 유형", "A:", "B:")):
            raise ValueError("Metadata_leakage_in_question")
        groups.setdefault(row["scenario_id"], {})[row["condition"]] = row
    if len(groups) != 24 or len({r["template_group_id"] for r in cases}) != 8:
        raise ValueError("24_worlds_8_rule_groups_required")
    for group in groups.values():
        if set(group) != set(CONDITIONS):
            raise ValueError("Complete_quartet_required")
        trap, clean, cf, cf_clean = (group[c] for c in CONDITIONS)
        if any(r["options"] != trap["options"] for r in group.values()):
            raise ValueError("Options_must_be_fixed_within_world")
        for prose, listed in ((trap, clean), (cf, cf_clean)):
            if prose["oracle"] != listed["oracle"]:
                raise ValueError("Clean_must_preserve_all_facts_and_query")
            if prose["atomic_facts"] != listed["atomic_facts"]:
                raise ValueError("Clean_must_preserve_fact_order")
        # Reversing a conditional swaps two symbols but is one rule edit.
        differences = [(s, k) for s in ("facts", "query") for k in trap["oracle"][s]
                       if trap["oracle"][s][k] != cf["oracle"][s][k]]
        if len(differences) != 1:
            raise ValueError("Exactly_one_decisive_fact_or_query_edit_required")
        section, key = differences[0]
        if trap["family"] == "belief_bias" and sum(
                left != right for left, right in zip(
                    trap["oracle"][section][key], cf["oracle"][section][key], strict=True)) != 1:
            raise ValueError("Only_one_categorical_relation_changes")
        if cf["correct_answer"] != trap["shortcut_answer"]:
            raise ValueError("Counterfactual_gold_must_flip_to_shortcut")


def json_bytes(payload):
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def build_artifacts():
    cases = build_cases()
    artifacts = {}
    for pack, families in PACKS.items():
        rows = [r for r in cases if r["family"] in families]
        artifacts[pack + ".json"] = json_bytes({
            "dataset_id": DATASET_ID + "_" + pack, "schema_version": 1,
            "screening_status": "unvalidated_candidate", "split_role": "development",
            "language": "ko", "n_cases": len(rows), "n_scenarios": len(rows) // 4,
            "n_template_rule_groups": len(families),
            "scope": "Template instances; no human or model screening; no sealed holdout.",
            "cases": rows,
        })
    example_fields = ["case_id", "scenario_id", "template_group_id", "family", "condition",
                      "split_role", "question", *"ABCD", "correct_answer", "lure_answer",
                      "shortcut_answer", "shortcut_is_correct", "rationale"]
    examples = [{**{k: r[k] for k in example_fields if k not in "ABCD"}, **r["options"]}
                for r in cases]
    artifacts["examples.csv"] = csv_bytes(examples, example_fields)
    private = []
    for form_index in range(4):
        rows = []
        for family_index, family in enumerate(FAMILIES):
            variant = (form_index + 2 * family_index) % 3
            condition = CONDITIONS[(form_index + family_index) % 4]
            case = next(r for r in cases if r["family"] == family
                        and r["scenario_id"].endswith(f"_{variant + 1:02d}")
                        and r["condition"] == condition)
            digest = hashlib.sha256(f"form{form_index + 1}|{case['case_id']}".encode()).hexdigest()
            item_id = digest[:16]
            rows.append({"item_id": item_id, "question": case["question"],
                         **case["options"], "response": ""})
            private.append({"form": f"form_{form_index + 1}", "item_id": item_id,
                            **{key: case[key] for key in (
                                "case_id", "scenario_id", "family", "condition",
                                "correct_answer", "lure_answer")}})
        # Opaque hash order avoids exposing the family authoring order.
        rows.sort(key=lambda row: row["item_id"])
        artifacts[f"participants/form_{form_index + 1}.csv"] = csv_bytes(
            rows, ["item_id", "question", *"ABCD", "response"])
    artifacts["private_key.csv"] = csv_bytes(
        private, ["form", "item_id", "case_id", "scenario_id", "family", "condition",
                  "correct_answer", "lure_answer"])
    artifacts["manifest.json"] = json_bytes({
        "dataset_id": DATASET_ID, "schema_version": 1,
        "screening_status": "unvalidated_candidate", "language": "ko",
        "n_cases": 96, "n_scenario_worlds": 24, "n_template_rule_groups": 8,
        "condition_counts": dict(Counter(r["condition"] for r in cases)),
        "correct_answer_counts": dict(sorted(Counter(r["correct_answer"] for r in cases).items())),
        "split_counts": {"development": 96}, "participant_forms": 4, "rows_per_form": 8,
        "limitations": [
            "All rows are unvalidated development candidates, not empirical trap successes.",
            "Three scenarios per family are template instances, not independent mechanisms.",
            ("The eight family names are hypotheses; belief-bias shares implication logic "
             "with conditional-direction."),
            "Clean changes prose into an ordered list, not necessarily the hypothesized mechanism.",
            "Forms are short pilot assignments, not a complete factorial human study.",
            ("Give each participant only one form; private_key.csv and examples.csv "
             "are researcher-only."),
        ],
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in sorted(artifacts.items())},
    })
    return artifacts


def write_or_check(output, *, check=False):
    artifacts = build_artifacts()
    output = Path(output)
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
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
    print(f"{action} 96 rows / 24 worlds / 8 rule groups: {args.output}")


if __name__ == "__main__":
    main()

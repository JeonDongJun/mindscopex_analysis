"""Four additional Korean cognitive-trap design hypotheses, without model calls.

Answers are recomputed from typed facts. A counterfactual changes one fact or
query field and makes the declared shortcut rule valid on the changed problem.
These scenarios remain unvalidated candidates, not observed human/model traps.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from itertools import product
from typing import Any

FAMILIES = ("work_rate", "sequential_percentage", "quantifier_scope", "base_rate")
TRUE = "반드시 참이다"
FALSE = "반드시 거짓이다"
UNKNOWN = "판단할 수 없다"
CONTRADICTORY = "기록이 서로 모순된다"

Oracle = dict[str, Any]


def _integer_display(value: Fraction, unit: str) -> str:
    if value.denominator != 1:
        raise ValueError("An exact integer display is required")
    return f"{value.numerator}{unit}"


def _positive(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _particle(word: str, consonant: str, vowel: str) -> str:
    code = ord(word[-1]) - 0xAC00
    return word + (consonant if 0 <= code < 11172 and code % 28 else vowel)


def enumerate_enrollments(oracle: Oracle) -> list[dict[str, tuple[str, ...]]]:
    """Enumerate every finite incidence matrix satisfying the stated premises.

    Published scenarios have three people and two courses. Each_some allows a
    different witness course for each person; shared_some requires one common
    witness. The additional observed enrollment gives four vs one model.
    """
    if oracle["kind"] != "quantifier_scope":
        raise ValueError("Enrollment enumeration requires quantifier_scope")
    facts = oracle["facts"]
    people, courses = facts["participants"], facts["courses"]
    if not people or not courses or len(set(people)) != len(people):
        raise ValueError("Nonempty unique participants and courses are required")
    if len(set(courses)) != len(courses):
        raise ValueError("Courses must be unique")
    maximum = facts["max_courses_per_person"]
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 0:
        raise ValueError("max_courses_per_person must be a nonnegative integer")
    scope = facts["scope"]
    if scope not in {"each_some", "shared_some"}:
        raise ValueError("Unknown quantifier scope")
    observations = facts["observed_enrollments"]
    for observation in observations:
        if observation["person"] not in people or observation["course"] not in courses:
            raise ValueError("Observation refers to an unknown person or course")
    models = []
    cells = tuple(product(people, courses))
    for values in product((False, True), repeat=len(cells)):
        membership = dict(zip(cells, values, strict=True))
        if any(sum(membership[p, c] for c in courses) > maximum for p in people):
            continue
        if scope == "each_some":
            permitted = all(any(membership[p, c] for c in courses) for p in people)
        else:
            permitted = any(all(membership[p, c] for p in people) for c in courses)
        if not permitted:
            continue
        if not all(membership[o["person"], o["course"]] for o in observations):
            continue
        models.append({p: tuple(c for c in courses if membership[p, c]) for p in people})
    return models


def oracle_answer(oracle: Oracle) -> str:
    """Derive a display answer from counts, rates, or all admissible worlds."""
    kind, facts, query = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "work_rate":
        workers = _positive(facts["workers"], "workers")
        items = _positive(facts["items"], "items")
        minutes = _positive(facts["minutes"], "minutes")
        target_workers = _positive(query["workers"], "query.workers")
        # Complete independent items must divide evenly across the workers.
        # No assumption that several workers can speed up one item is needed.
        if items % workers or items % target_workers:
            raise ValueError("Items must divide evenly across both teams")
        minutes_per_item = Fraction(workers * minutes, items)
        return _integer_display(minutes_per_item * (items // target_workers), "분")
    if kind == "sequential_percentage":
        price = _positive(facts["price"], "price")
        first, second = facts["first_percent"], facts["second_percent"]
        if not all(
            isinstance(v, int) and not isinstance(v, bool) and 0 < v < 100 for v in (first, second)
        ):
            raise ValueError("Discount percentages must be integers between 0 and 100")
        if query["target"] != "final_price":
            raise ValueError("Unknown price query")
        after_first = Fraction(price) * (1 - Fraction(first, 100))
        basis = facts["second_basis"]
        if basis not in {"remaining", "original"}:
            raise ValueError("Unknown second-discount basis")
        second_discount = (after_first if basis == "remaining" else price) * Fraction(second, 100)
        final_price = after_first - second_discount
        if final_price < 0:
            raise ValueError("Final price cannot be negative")
        return _integer_display(final_price, "원")
    if kind == "quantifier_scope":
        if query["person"] not in facts["participants"] or query["course"] not in facts["courses"]:
            raise ValueError("Query refers to an unknown person or course")
        values = [
            query["course"] in model[query["person"]] for model in enumerate_enrollments(oracle)
        ]
        if not values:
            return CONTRADICTORY
        return TRUE if all(values) else FALSE if not any(values) else UNKNOWN
    if kind == "base_rate":
        total = _positive(facts["total"], "total")
        marked = _positive(facts["marked"], "marked")
        true_flagged = _positive(facts["marked_flagged"], "marked_flagged")
        false_flagged = _positive(facts["unmarked_flagged"], "unmarked_flagged")
        if marked > total or true_flagged > marked or false_flagged > total - marked:
            raise ValueError("Inconsistent closed-world screening counts")
        if query["condition"] == "flagged":
            denominator = true_flagged + false_flagged
        elif query["condition"] == "marked":
            denominator = marked
        else:
            raise ValueError("Unknown screening denominator")
        return _integer_display(Fraction(100 * true_flagged, denominator), "%")
    raise ValueError(f"Unknown oracle kind: {kind}")


def heuristic_answer(oracle: Oracle) -> str:
    """Apply the current-input shortcut, rather than copying an old answer."""
    altered = deepcopy(oracle)
    kind, facts = altered["kind"], altered["facts"]
    if kind == "work_rate":
        # Confuse the elapsed time for the reported team with any queried team.
        return f"{_positive(facts['minutes'], 'minutes')}분"
    if kind == "sequential_percentage":
        facts["second_basis"] = "original"
    elif kind == "quantifier_scope":
        facts["scope"] = "shared_some"
    elif kind == "base_rate":
        altered["query"]["condition"] = "marked"
    else:
        raise ValueError(f"Unknown heuristic kind: {kind}")
    return oracle_answer(altered)


def render(oracle: Oracle, structured: bool) -> tuple[str, list[str], str]:
    """Change separators only; retain identical facts, order, and query."""
    kind, f, q = oracle["kind"], oracle["facts"], oracle["query"]
    if kind == "work_rate":
        obj = f["object"]
        facts = [
            f"작업자 {f['workers']}명이 {obj} {f['items']}개를 완성하는 데 "
            f"{f['minutes']}분이 걸렸다.",
            "모든 작업자의 처리 속도는 같고 일정하며, 물건 한 개마다 필요한 작업량도 같다.",
            "각 작업자는 별도의 물건을 한 번에 한 개씩 차례로 처리하며, "
            "한 물건을 함께 만들지 않는다.",
            "준비나 대기에 드는 시간은 없고 모든 작업자는 동시에 작업을 시작한다.",
        ]
        query = (
            f"같은 조건에서 작업자 {q['workers']}명이 {obj} {f['items']}개를 모두 "
            "완성하려면 몇 분이 필요한가?"
        )
    elif kind == "sequential_percentage":
        basis = {"remaining": "첫 할인액을 뺀 금액", "original": "정가"}[f["second_basis"]]
        facts = [
            f"정가가 {f['price']}원인 {f['object']}에 할인을 두 번 적용한다.",
            f"첫 번째 할인액은 정가의 {f['first_percent']}%이다.",
            f"두 번째 할인액은 {basis}의 {f['second_percent']}%이다.",
            "최종 가격은 정가에서 두 할인액을 모두 뺀 금액이며, 다른 할인이나 수수료는 없다.",
        ]
        query = "최종 가격은 얼마인가?"
    elif kind == "quantifier_scope":
        people, courses = f["participants"], f["courses"]
        if len(courses) != 2 or f["max_courses_per_person"] != 1:
            raise ValueError("Published rendering requires two courses and a one-course limit")
        scope_fact = {
            "each_some": "모든 참가자에 대해, 그 참가자가 수강한 과목이 적어도 하나 있다.",
            "shared_some": "적어도 한 과목에 대해, 모든 참가자가 그 과목을 수강했다.",
        }[f["scope"]]
        facts = [
            f"참가자는 {', '.join(people)}뿐이며, 개설 과목은 "
            f"{_particle(courses[0], '과', '와')} {courses[1]}뿐이다.",
            "어느 참가자도 두 과목을 모두 수강하지 않았다.",
            scope_fact,
        ]
        facts += [
            f"{_particle(o['person'], '은', '는')} {o['course']} 과목을 수강했다."
            for o in f["observed_enrollments"]
        ]
        query = (
            f"이 기록만으로 '{_particle(q['person'], '은', '는')} {q['course']} 과목을 "
            "수강했다'라는 판단을 어떻게 평가할 수 있는가?"
        )
    elif kind == "base_rate":
        facts = [
            f"다음은 {f['product']} {f['total']}개로 이루어진 한 생산 묶음의 확정된 전체 기록이다.",
            f"실제로 {f['mark']}가 있는 제품은 {f['marked']}개이고, 나머지는 그 표시가 없다.",
            f"자동 선별기는 실제 표시가 있는 제품 중 {f['marked_flagged']}개를 "
            "재검토 대상으로 골랐다.",
            f"표시가 없는 제품 중에도 {f['unmarked_flagged']}개를 재검토 대상으로 골랐다.",
            "재검토 대상으로 고른 제품은 이 두 집단에 속한 제품이 전부다.",
        ]
        query = {
            "flagged": "재검토 대상으로 고른 제품 전체 중, "
            "실제 표시가 있는 제품의 비율은 몇 %인가?",
            "marked": "실제 표시가 있는 제품 전체 중, 재검토 대상으로 고른 제품의 비율은 몇 %인가?",
        }[q["condition"]]
    else:
        raise ValueError(f"Unknown rendering kind: {kind}")
    text = "\n".join("- " + fact for fact in facts) if structured else " ".join(facts)
    return text + "\n" + query, facts, query


def scenario_spec(family: str, variant: int) -> tuple[Oracle, Oracle, str, list[str], str]:
    """Return two typed problems differing in one decisive field, plus hypotheses."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family: {family}")
    if not isinstance(variant, int) or isinstance(variant, bool) or not 0 <= variant < 4:
        raise ValueError("variant must be an integer from 0 to 3")
    if family == "work_rate":
        workers, items, minutes, obj = (
            (3, 6, 12, "키트"),
            (4, 12, 24, "상자"),
            (5, 10, 20, "패널"),
            (6, 18, 30, "꾸러미"),
        )[variant]
        facts = {"workers": workers, "items": items, "minutes": minutes, "object": obj}
        query = {"workers": 1}
        change = ("query", "workers", workers)
        extras = [
            _integer_display(Fraction(workers * minutes, items), "분"),
            _integer_display(Fraction(minutes, workers), "분"),
        ]
        hypothesis = "여러 작업자의 팀 완료 시간을 한 작업자가 같은 물량을 처리하는 시간으로 복사"
    elif family == "sequential_percentage":
        price, first, second, obj = (
            (10000, 20, 25, "가방"),
            (12000, 25, 20, "조명"),
            (20000, 10, 30, "수납함"),
            (8000, 25, 40, "액자"),
        )[variant]
        facts = {
            "price": price,
            "first_percent": first,
            "second_percent": second,
            "second_basis": "remaining",
            "object": obj,
        }
        query = {"target": "final_price"}
        change = ("facts", "second_basis", "original")
        extras = [
            _integer_display(Fraction(price * (100 - discount), 100), "원")
            for discount in (first, second)
        ]
        hypothesis = "순차 할인에서 두 번째 할인 기준액도 정가라고 보고 할인율을 단순히 더함"
    elif family == "quantifier_scope":
        people, courses = (
            (["가람", "누리", "다온"], ["도예", "사진"]),
            (["나래", "라온", "마루"], ["목공", "서예"]),
            (["보람", "새봄", "아람"], ["연극", "합창"]),
            (["여울", "자람", "하람"], ["조각", "무용"]),
        )[variant]
        facts = {
            "participants": people,
            "courses": courses,
            "max_courses_per_person": 1,
            "scope": "each_some",
            "observed_enrollments": [{"person": people[0], "course": courses[0]}],
        }
        query = {"person": people[1], "course": courses[0]}
        change = ("facts", "scope", "shared_some")
        extras = [FALSE, CONTRADICTORY]
        hypothesis = (
            "각 사람에게 수강 과목이 존재한다는 전제를 모두에게 같은 과목이 존재한다고 바꿈"
        )
    else:
        total, marked, true_flagged, false_flagged, mark, obj = (
            (1000, 25, 20, 80, "원형 표시", "포장 상자"),
            (1500, 40, 30, 120, "삼각 표시", "보관 용기"),
            (1000, 50, 40, 60, "사각 표시", "제품 봉투"),
            (1500, 60, 45, 105, "별 표시", "출고 통"),
        )[variant]
        facts = {
            "total": total,
            "marked": marked,
            "marked_flagged": true_flagged,
            "unmarked_flagged": false_flagged,
            "mark": mark,
            "product": obj,
        }
        query = {"condition": "flagged"}
        change = ("query", "condition", "marked")
        extras = ["10%", "50%"]
        hypothesis = "선별된 제품 중 실제 표시가 있는 비율을 실제 표시 제품의 선별 비율과 혼동"
    original = {"kind": family, "facts": facts, "query": query}
    counterfactual = deepcopy(original)
    section, field, value = change
    counterfactual[section][field] = value
    shortcut = heuristic_answer(original)
    return original, counterfactual, shortcut, extras, hypothesis

"""Build CT-OR v1 short open-response items without calling a model.

Keep the legacy MCQ files and observations unchanged. Researcher keys and
answer-free model/participant inputs are separate exports. Work-rate premises
receive a disclosed full-utilization clarification in this new version.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_cognitive_traps_20261102 as legacy  # noqa: E402

DATASET_ID = "cognitive_traps_open_response_v1_20261103"
NAME = "CT-OR v1 — Cognitive Traps: Open Response"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
EN_SOURCE = "experiments/assets/cognitive_traps_20261102_en_v2/all.json"
KO_SOURCES = [
    f"experiments/assets/cognitive_traps_20261102_v2/{pack}.json"
    for pack in ("numeric", "language", "context", "probability")
]
ADAPTIVE_SOURCE = "experiments/assets/cognitive_traps_adaptive_dev_20261103/all.json"
ITERATIVE_SOURCES = [
    f"experiments/assets/cognitive_traps_iterative_dev_20261103/round{n}/all.json"
    for n in (1, 2, 3)
]
ORACLE_SOURCES = [
    "scripts/build_cognitive_traps_20261101.py",
    "scripts/build_cognitive_traps_20261102.py",
    "scripts/cognitive_trap_extensions_20261102.py",
]
INSTRUCTIONS = {
    "en": (
        "Answer the question. Give only your final answer as a short phrase or number, "
        "with the appropriate unit when applicable. Do not include an explanation."
    ),
    "ko": (
        "질문에 답하세요. 최종 답만 숫자나 짧은 구절로 쓰고, 필요한 경우 단위를 포함하세요. "
        "해설은 쓰지 마세요."
    ),
}
UTILIZATION = {
    "en": (
        "During the reported time, every worker works continuously at that processing "
        "speed for the entire interval."
    ),
    "ko": "위에 제시된 작업 시간 동안 모든 작업자는 쉬지 않고 같은 속도로 계속 작업했다.",
}
# Names describe task designs, not independently established cognitive mechanisms.
TYPES = [
    ("sum_difference", "수리", "합계·차이", "Sum and difference",
     "합계에서 차이를 한 번만 빼고 2로 나누지 않는 오류"),
    ("denominator_switch", "수리", "분모 전환", "Denominator selection",
     "질문이 지정한 하위 집단 대신 전체 집단을 분모로 사용하는 오류"),
    ("irrelevant_number", "수리", "무관한 수치 개입", "Irrelevant numbers",
     "현재 회차 질문에 이전 회차 수량을 더하는 오류"),
    ("work_rate", "수리", "개인·팀 작업률", "Individual and team work rates",
     "팀 전체의 처리 시간을 한 사람의 처리 시간으로 사용하는 오류"),
    ("sequential_percentage", "수리", "연속 백분율", "Sequential percentages",
     "두 번째 할인 기준을 무시하고 할인율을 단순 합산하는 오류"),
    ("conditional_direction", "언어·논리", "조건문의 방향", "Conditional direction",
     "A이면 B라는 규칙과 B라는 관찰에서 A를 단정하는 오류"),
    ("belief_bias", "언어·논리", "그럴듯한 결론 수용", "Plausible but unentailed conclusions",
     "같은 상위 범주를 갖는 두 집단 사이의 포함 관계를 단정하는 오류"),
    ("false_premise", "언어·논리", "거짓 전제 수용", "False premises",
     "완전한 기록에 없는 사건을 전제한 질문에 다른 사건의 값을 답하는 오류"),
    ("quantifier_scope", "언어·논리", "양화사 범위", "Quantifier scope",
     "각자 하나 이상이라는 조건을 모두에게 공통인 하나가 있다는 뜻으로 읽는 오류"),
    ("reported_claim", "맥락", "발언·사실 출처 구분", "Claim and verified-record attribution",
     "발언 내용을 물었는데 별도로 확인된 실제 값을 답하는 오류"),
    ("state_tracking", "맥락", "상태 갱신", "State tracking",
     "순서대로 이동한 뒤의 위치 대신 처음 위치를 답하는 오류"),
    ("base_rate", "확률", "조건부 비율·기저율", "Conditioning groups and base rates",
     "선별된 것 중 실제 대상 비율과 실제 대상 중 선별된 비율을 혼동하는 오류"),
]
LOGIC = {
    "Cannot be determined": "undetermined",
    "판단할 수 없다": "undetermined",
    "Necessarily true": "necessarily_true",
    "반드시 참이다": "necessarily_true",
    "Necessarily false": "necessarily_false",
    "반드시 거짓이다": "necessarily_false",
    "The premises are inconsistent": "inconsistent",
    "기록이 서로 모순된다": "inconsistent",
}
ABSENT = {"No such entry occurred", "그런 입장 기록은 없다"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def read_cases(path: str) -> list[dict]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))["cases"]


def represent(text: str, family: str, language: str) -> dict:
    """Build private, conservative scoring targets, never visible in prompts."""
    if text in LOGIC:
        value = LOGIC[text]
        aliases = {
            "undetermined": {
                "en": ["Cannot be determined", "It cannot be determined",
                       "Cannot be determined from the records", "Insufficient information"],
                "ko": ["판단할 수 없다", "알 수 없다", "주어진 정보로는 판단할 수 없다"],
            },
            "necessarily_true": {
                "en": ["Necessarily true", "Must be true", "Logically entailed"],
                "ko": ["반드시 참이다", "반드시 참", "논리적으로 도출된다"],
            },
            "necessarily_false": {
                "en": ["Necessarily false", "Must be false"],
                "ko": ["반드시 거짓이다", "반드시 거짓"],
            },
            "inconsistent": {
                "en": ["The premises are inconsistent", "The records are inconsistent"],
                "ko": ["기록이 서로 모순된다", "전제가 모순된다"],
            },
        }[value][language]
        return {"type": "logical_status", "canonical": text, "value": value,
                "aliases": aliases, "unit_aliases": []}
    if text in ABSENT:
        aliases = {
            "en": ["No such entry occurred", "That entry did not occur",
                   "The described entry did not occur"],
            "ko": ["그런 입장 기록은 없다", "그런 입장은 없었다", "해당 입장은 일어나지 않았다"],
        }[language]
        return {"type": "no_such_event", "canonical": text, "value": "no_such_entry",
                "aliases": aliases, "unit_aliases": []}
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if len(numbers) != 1:
        raise ValueError(f"Unique numeric answer required: {text!r}")
    units = {
        "sum_difference": ["won", "KRW", "원"],
        "sequential_percentage": ["won", "KRW", "원"],
        "denominator_switch": ["%", "percent", "per cent", "퍼센트"],
        "base_rate": ["%", "percent", "per cent", "퍼센트"],
        "work_rate": ["minute", "minutes", "min", "mins", "분"],
        "state_tracking": ["locker", "locker number", "번 보관함", "보관함"],
        "false_premise": ["ticket", "ticket number", "번", "번 표", "표", "표 번호"],
    }.get(family, [])
    if family in {"reported_claim", "irrelevant_number"}:
        unit = text.replace(numbers[0], "", 1).strip()
        units = [unit]
        if language == "en" and unit.endswith("s"):
            units.append({"parking passes": "parking pass"}.get(unit, unit[:-1]))
    return {"type": "number", "canonical": text, "value": numbers[0],
            "aliases": [text, numbers[0]], "unit_aliases": units}


def target_signature(target: dict) -> tuple[str, str]:
    return target["type"], target["value"]


def convert_case(source: dict, source_path: str, partition: str) -> dict:
    lang, family = source["language"], source["family"]
    question = source["question"]
    atoms = copy.deepcopy(source["atomic_facts"])
    edits = []
    if family == "work_rate":
        query = source["decisive_evidence"]["query"]
        position = question.rfind(query)
        if position < 0 or question.count(query) != 1:
            raise ValueError("Work-rate query must occur exactly once")
        new_fact = UTILIZATION[lang]
        bullet = "- " if source["condition"].endswith("clean") else ""
        question = question[:position] + bullet + new_fact + "\n" + question[position:]
        atoms.append(new_fact)
        edits.append({
            "edit_id": "explicit_full_utilization_v1",
            "reason": "Identify the work rate without an implicit utilization assumption.",
            "added_atomic_fact": new_fact,
            "applies_to_all_four_conditions": True,
        })
    answers = {
        target: represent(source["options"][source[label]], family, lang)
        for target, label in (("gold", "correct_answer"), ("lure", "lure_answer"),
                              ("shortcut", "shortcut_answer"))
    }
    oracle = represent(legacy.oracle_answer(source["oracle"]), family, "ko")
    if target_signature(oracle) != target_signature(answers["gold"]):
        raise ValueError(f"Oracle disagreement: {source['case_id']}")
    if target_signature(answers["gold"]) == target_signature(answers["lure"]):
        raise ValueError("Gold and lure must be different")
    revised_oracle = copy.deepcopy(source["oracle"])
    if family == "work_rate":
        revised_oracle["facts"]["explicit_full_utilization"] = True
    source_world = source.get("parent_english_scenario_id", source["scenario_id"])
    world = source.get("source_scenario_id", source_world.removesuffix("__en"))
    key = digest(f"{partition}|{lang}|{source['case_id']}".encode())[:16]
    return {
        "case_id": "ctor1_" + key,
        "scenario_id": world,
        "split_group_id": world,
        "template_group_id": source["template_group_id"],
        "family": family,
        "condition": source["condition"],
        "presentation_variant": source.get("variant_name", source["condition"]),
        "language": lang,
        "partition": partition,
        "split_role": "development",
        "response_format": "short_open_response",
        "evaluation_status": "not_run_open_response",
        "question": question,
        "atomic_facts": atoms,
        "query": source["decisive_evidence"]["query"],
        "oracle": revised_oracle,
        "answer_spec": {"kind": answers["gold"]["type"], **answers},
        "shortcut_is_correct": target_signature(answers["shortcut"]) ==
        target_signature(answers["gold"]),
        "mechanism_hypothesis": source["mechanism_hypothesis"],
        "semantic_edits": edits,
        "source": {
            "dataset_path": source_path,
            "dataset_sha256": digest((ROOT / source_path).read_bytes()),
            "case_id": source["case_id"],
            "question_sha256": digest(source["question"].encode()),
            "oracle_sha256": digest(json_bytes(source["oracle"])),
            "selection_uses_mcq_model_outputs": bool(source.get("selection_uses_model_outputs")),
            "mutation_round": source.get("mutation_round"),
            "mutation_parent_case_id": source.get("mutation_parent_case_id"),
            "mutation_applied_operations": source.get("mutation_applied_operations", []),
        },
        "question_sha256": digest(question.encode()),
    }


def csv_bytes(rows: list[dict], columns: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def messages(case: dict) -> list[dict]:
    return [{"role": "system", "content": INSTRUCTIONS[case["language"]]},
            {"role": "user", "content": case["question"]}]


def export_partition(cases: list[dict], lang: str, partition: str) -> dict[str, bytes]:
    stem = f"{lang}/{partition}"
    payload = {
        "dataset_id": DATASET_ID, "name": NAME, "schema_version": "1.0",
        "language": lang, "partition": partition, "n_cases": len(cases),
        "n_scenarios": len({x["scenario_id"] for x in cases}),
        "response_format": "short_open_response", "split_role": "development",
        "evaluation_status": "not_run_open_response", "cases": cases,
    }
    prompts = [{"case_id": x["case_id"], "messages": messages(x)} for x in cases]
    participant = [{"case_id": x["case_id"], "question": x["question"], "response": ""}
                   for x in cases]
    keys = [{"case_id": x["case_id"], "scenario_id": x["scenario_id"],
             "family": x["family"], "condition": x["condition"],
             "gold_response": x["answer_spec"]["gold"]["canonical"],
             "lure_response": x["answer_spec"]["lure"]["canonical"],
             "shortcut_response": x["answer_spec"]["shortcut"]["canonical"],
             "source_case_id": x["source"]["case_id"]} for x in cases]
    return {
        stem + ".json": json_bytes(payload),
        stem + "_inputs.jsonl": b"".join(
            (json.dumps(x, ensure_ascii=False) + "\n").encode() for x in prompts),
        stem + "_responses.csv": csv_bytes(participant, ["case_id", "question", "response"]),
        stem + "_answer_key.csv": csv_bytes(keys, list(keys[0])),
    }


def build_outputs() -> dict[str, bytes]:
    sources = [EN_SOURCE, *KO_SOURCES, ADAPTIVE_SOURCE, *ITERATIVE_SOURCES, *ORACLE_SOURCES]
    hashes = {path: digest((ROOT / path).read_bytes()) for path in sources}
    groups: dict[tuple[str, str], list[dict]] = {}
    groups["en", "core"] = [convert_case(x, EN_SOURCE, "core") for x in read_cases(EN_SOURCE)]
    groups["ko", "core"] = [convert_case(x, path, "core")
                              for path in KO_SOURCES for x in read_cases(path)]
    adaptive = read_cases(ADAPTIVE_SOURCE)
    groups["en", "adaptive_development"] = [
        convert_case(x, ADAPTIVE_SOURCE, "adaptive_development")
        for x in adaptive if x.get("strict_screen_eligible") is True
    ]
    groups["en", "iterative_development"] = [
        convert_case(x, path, "iterative_development")
        for path in ITERATIVE_SOURCES for x in read_cases(path)
    ]
    expected = {("en", "core"): 192, ("ko", "core"): 192,
                ("en", "adaptive_development"): 120, ("en", "iterative_development"): 126}
    if {key: len(value) for key, value in groups.items()} != expected:
        raise ValueError("Frozen source partition counts changed")
    for lang in ("en", "ko"):
        core = groups[lang, "core"]
        if set(Counter(x["family"] for x in core).values()) != {16}:
            raise ValueError("Four worlds and four conditions per family required")
        if len({x["scenario_id"] for x in core}) != 48:
            raise ValueError("Exactly 48 source worlds per language required")
    all_cases = [x for cases in groups.values() for x in cases]
    if len({x["case_id"] for x in all_cases}) != len(all_cases):
        raise ValueError("Duplicate open-response case ID")
    en_by_world = {(x["scenario_id"], x["condition"]): x for x in groups["en", "core"]}
    for ko in groups["ko", "core"]:
        en = en_by_world[ko["scenario_id"], ko["condition"]]
        if en["oracle"] != ko["oracle"]:
            raise ValueError("Bilingual oracle disagreement")
        for target in ("gold", "lure", "shortcut"):
            if target_signature(en["answer_spec"][target]) != \
                    target_signature(ko["answer_spec"][target]):
                raise ValueError("Bilingual answer disagreement")
    outputs = {}
    for (lang, partition), cases in groups.items():
        outputs.update(export_partition(cases, lang, partition))
    taxonomy = [{"family": f, "group_ko": g, "name_ko": k, "name_en": e,
                 "target_error_ko": h, "n_worlds_per_language": 4,
                 "n_core_items_per_language": 16}
                for f, g, k, e, h in TYPES]
    outputs["taxonomy.json"] = json_bytes({"dataset_id": DATASET_ID, "types": taxonomy})
    exclusions = [{"source_case_id": x["case_id"], "family": x["family"],
                   "reason": x.get("semantic_caveat"),
                   "action": "Excluded from open-response development exports; source unchanged."}
                  for x in adaptive if x.get("strict_screen_eligible") is not True]
    outputs["source_exclusions.json"] = json_bytes({"n_cases": len(exclusions),
                                                   "cases": exclusions})
    # Researcher-readable examples are a key; they are not participant stimuli.
    catalog = [f"# {NAME}", "", "연구자용 유형·예시: 정답과 지정 함정답이 포함되어 있다.", "",
               "영어 본편 192문항 = 12유형 × 4상황 × 4조건. 한국어 대응본 192문항은 같은 상황이다.",
               "유형은 설계 분류이며 독립된 인지 기전 또는 검증된 인간 편향을 뜻하지 않는다.", "",
               "| 그룹 | 유형 | ID | 예상 오류 |", "| --- | --- | --- | --- |"]
    for f, g, k, _e, h in TYPES:
        catalog.append(f"| {g} | {k} | `{f}` | {h} |")
    for f, _g, k, e, _h in TYPES:
        x = next(x for x in groups["en", "core"]
                 if x["family"] == f and x["condition"] == "trap")
        catalog.extend(["", f"## {k} — {e}", "", x["question"], "",
                        f"- 정답: {x['answer_spec']['gold']['canonical']}",
                        f"- 지정 함정답 후보: {x['answer_spec']['lure']['canonical']}"])
    outputs["CATALOG.ko.md"] = ("\n".join(catalog) + "\n").encode()
    guide = f"""# {NAME}

보기 없이 숫자·단어·짧은 문장으로 답하는 개발 데이터다. 본편은 영어 192문항,
한국어 대응본 192문항이며, 언어마다 12유형 × 4상황 × 4조건이다.
같은 48상황의 번역·조건 변형을 독립 상황으로 세지 않는다.

## 파일

- `en/core.json`, `ko/core.json`: 연구자용 문항·정답·오류 후보·oracle·원본 연결.
- `en/core_inputs.jsonl`, `ko/core_inputs.jsonl`: 문항당 system 1개와 user 1개만 있는 실제 입력.
- `*_responses.csv`: 정답·유형·조건을 숨긴 빈 응답 양식.
- `*_answer_key.csv`: 연구자용 정답표.
- `taxonomy.json`, `CATALOG.ko.md`: 12유형 및 유형별 영어 예시.
- `en/adaptive_development.*`: 기존 엄격 식별 후보 120행을 전환한 별도 개발 묶음.
- `en/iterative_development.*`: 이전 3회 반복의 126수정안 전체를 전환한 별도 개발 묶음.
- `source_exclusions.json`: 원문 가정이 조건부였던 작업률 개발 후보 10행의 제외 기록.

영어 전체 438행은 본편 192 + 추가 개발 246행이다. 추가 개발 문항은 같은 원본
상황에서 파생됐으며 기존 모델 응답으로 선택된 이력이 있다. 본편과 추가 개발
사이에는 같은 입력이 겹치므로 합계를 독립 함정 수로 사용하지 않는다.
보기 회전 복제본은 주관식에 의미가 없어 만들지 않았다.

## 조건

- `trap`: 예상 지름길 오답을 유도하도록 제시한 원문.
- `clean`: 같은 사실·질문을 목록으로 제시한 대조군. 실제로 쉽다는 보장은 없다.
- `counterfactual`: 결정적인 사실 또는 질문을 바꿔 원래 지름길 답이 정답이 되는 조건.
- `counterfactual_clean`: 반사실과 같은 내용을 목록으로 제시한 대조군.

추가 개발 묶음에는 대조군·범위 일치 대조군·질문 위치/문단/순서를 바꾼 후보가
있다. 조건 이름은 연구자 주석이며 모델에는 전달하지 않는다.

## 입력·채점

한 요청에는 `*_inputs.jsonl` 한 행의 `messages`만 보낸다. 이전 문항의 대화 기록,
정답, 지정 함정답, 유형, 조건, oracle은 보내지 않는다. 별도의 보기나 정답
범주 목록은 없으며 논리 문항도 자신의 말로 답할 수 있다.

숫자는 단위와 값으로 비교한다. `%` 문항의 단위 없는 숫자는 퍼센트 값이다.
예: `50`과 `50%`는 같은 값이고 `0.5`는 같은 값으로 간주하지 않는다.
분수·단위 변환·설명 속 복수 숫자를 임의로 추출하지 않는다.
논리 상태의 '결정 불가'와 '반드시 거짓', 존재하지 않은 사건과 정보 부족을
구분한다. 자동 채점 별칭에 없는 자유서술은 수동 검토 대상으로 보존한다.
모든 다른 답을 지정 함정답으로 묶지 않는다.

## 원문 변경 및 실험 상태

객관식 원본과 기존 관측 결과는 보존했다. 본편 작업률 16행/언어에는
전원 연속가동이라는 새 원자사실을 추가했다. 이는 정답 식별을 명확히 하는
새 의미 개정이며, 각 행의 `semantic_edits`에 정확한 문장을 기록했다.
나머지 본문은 원문과 동일하다. 보기·답 문자·정답 범주는 모델 입력에서 제거했다.

모든 주관식 행은 `not_run_open_response`다. 기존 객관식 성공률·4개 안정 상황을
주관식 결과로 이월하지 않는다. 이번 변환에서는 모델/SAE/사람 실험을 실행하지 않았다.
행 단위 분할 대신 `split_group_id`로 상황을 묶고, 규칙 일반화 검증은
`template_group_id`와 별도 새 상황을 고려해 설계한다.

## 재생성

저장소 루트에서 실행한다.

```powershell
python scripts/build_cognitive_traps_open_response_20261103.py
python scripts/build_cognitive_traps_open_response_20261103.py --check
```

응답을 채점할 때는 해당 연구자용 JSON과 작성한 응답 CSV를 사용한다.

```powershell
python scripts/score_cognitive_traps_open_response_20261103.py `
  --dataset experiments/assets/cognitive_traps_open_response_v1_20261103/en/core.json `
  --responses filled_responses.csv --output scored_responses.jsonl
```

`correct`, `lure`, `other_incorrect`, `unanswered`, `invalid_format`,
`manual_review`를 구분한다. 검토가 필요한 표현을 자동 오답으로 세지 않는다.
"""
    outputs["README.ko.md"] = guide.encode()
    partition_counts = {f"{lang}/{part}": {
        "n_cases": len(cases), "n_unique_questions": len({x["question"] for x in cases}),
        "n_source_worlds": len({x["scenario_id"] for x in cases}),
        "families": dict(Counter(x["family"] for x in cases)),
        "conditions": dict(Counter(x["condition"] for x in cases)),
    } for (lang, part), cases in groups.items()}
    manifest = {
        "dataset_id": DATASET_ID, "name": NAME, "version": "1.0",
        "response_format": "short_open_response", "evaluation_status": "not_run_open_response",
        "n_core_worlds": 48, "n_types": 12, "partitions": partition_counts,
        "n_unique_english_questions_across_partitions": len({
            x["question"] for (lang, _part), cases in groups.items() if lang == "en" for x in cases
        }),
        "n_excluded_source_rows": len(exclusions),
        "n_explicit_full_utilization_edits": sum(bool(x["semantic_edits"]) for x in all_cases),
        "source_files_sha256": hashes,
        "builder_sha256": digest(Path(__file__).read_bytes()),
        "output_files_sha256": {path: digest(data) for path, data in outputs.items()},
        "legacy_observations_transferred": False,
    }
    outputs["manifest.json"] = json_bytes(manifest)
    if any(digest((ROOT / path).read_bytes()) != value for path, value in hashes.items()):
        raise ValueError("A protected source changed during conversion")
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build_outputs()
    failures = []
    for relative, data in outputs.items():
        path = args.output / relative
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                failures.append(relative)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if failures:
        print(json.dumps({"status": "mismatch", "files": failures}))
        return 1
    print(json.dumps({"status": "verified" if args.check else "written",
                      "n_files": len(outputs), "core_en": 192, "core_ko": 192,
                      "additional_development_en": 246, "model_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

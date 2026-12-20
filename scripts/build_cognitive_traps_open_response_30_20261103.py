"""Expand CT-OR to 30 situation quartets per family, preserving the v1 core.

The 360 base situations have 1,440 condition inputs per language. The bilingual
versions and condition variants share one analysis group. No model is called.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_cognitive_traps_open_response_20261103 as v1  # noqa: E402
from scripts import cognitive_traps_open_response_expansion_20261103 as author  # noqa: E402

DATASET_ID = "cognitive_traps_open_response_v2_30_20261103"
NAME = "CT-OR v2-30 — Cognitive Traps: Open Response"
DEFAULT_OUTPUT = ROOT / "experiments/assets" / DATASET_ID
V1_ROOT = "experiments/assets/cognitive_traps_open_response_v1_20261103"
FAMILIES = tuple(x[0] for x in v1.TYPES)
SPLITS = ("feature_discovery", "feature_validation", "reserved_test")
SOURCE_PATHS = [f"{V1_ROOT}/{lang}/core.json" for lang in ("en", "ko")] + [
    "scripts/build_cognitive_traps_open_response_20261103.py",
    "scripts/build_cognitive_traps_20261101.py",
    "scripts/build_cognitive_traps_20261102.py",
    "scripts/cognitive_trap_extensions_20261102.py",
    "scripts/cognitive_traps_open_response_expansion_20261103.py",
    "scripts/score_cognitive_traps_open_response_20261103.py",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


@cache
def solve(serialized):
    return v1.legacy.oracle_answer(json.loads(serialized))


def oracle_answer(oracle):
    return solve(json.dumps(oracle, sort_keys=True, ensure_ascii=False))


def answer_target(oracle, context, lang):
    family = oracle["kind"]
    raw = oracle_answer(oracle)
    target = v1.represent(raw, family, "ko")
    if lang == "ko":
        return target
    if target["type"] == "logical_status":
        text = {
            "undetermined": "Cannot be determined",
            "necessarily_true": "Necessarily true",
            "necessarily_false": "Necessarily false",
            "inconsistent": "The premises are inconsistent",
        }[target["value"]]
    elif target["type"] == "no_such_event":
        text = "No such entry occurred"
    else:
        value, g = target["value"], context["group"]
        if family in {"sum_difference", "sequential_percentage"}:
            text = value + " won"
        elif family in {"denominator_switch", "base_rate"}:
            text = value + "%"
        elif family == "work_rate":
            text = value + " minutes"
        elif family == "false_premise":
            text = "Ticket " + value
        elif family == "state_tracking":
            text = "Locker " + value
        else:
            noun = (
                author.TICKET_OBJECTS if family == "irrelevant_number" else author.CLAIM_OBJECTS
            )[g]
            text = value + " " + noun[1]
    result = v1.represent(text, family, "en")
    if family in {"irrelevant_number", "reported_claim"}:
        noun = (author.TICKET_OBJECTS if family == "irrelevant_number" else author.CLAIM_OBJECTS)[
            context["group"]
        ]
        result["unit_aliases"] = list(noun[1:])
    return result


def semantic_regions(question, facts, query):
    result = {}
    for label, text in [(f"atomic_fact_{i:02d}", fact) for i, fact in enumerate(facts)] + [
        ("target_query", query)
    ]:
        if question.count(text) != 1:
            raise ValueError(f"Unique exact semantic region required: {label}")
        start = question.index(text)
        result[label] = {"text": text, "char_start": start, "char_end": start + len(text)}
    return result


def analysis_design(family, context=None):
    if context is None:
        return {
            "analysis_split": "feature_discovery",
            "origin": "retained_v1_core",
            "material_group_id": family + "__v1_archive",
            "surface_style_id": "retained_v1",
            "selection_uses_model_outputs_for_this_expansion": False,
            "prior_mcq_exposure": True,
        }
    group = context["group"]
    split = (
        "feature_discovery"
        if group < 3
        else "feature_validation"
        if group == 3
        else "reserved_test"
    )
    return {
        "analysis_split": split,
        "origin": "new_authored_situation",
        "material_group_id": f"{family}__new_material_{group + 1:02d}",
        "surface_style_id": f"query_style_{context['style'] + 1}",
        "selection_uses_model_outputs_for_this_expansion": False,
        "prior_mcq_exposure": False,
    }


def new_quartet(family, index, lang):
    original, cf, context, edit = author.specification(family, index)
    original_gold = answer_target(original, context, lang)
    shortcut = answer_target(cf, context, lang)
    if v1.target_signature(original_gold) == v1.target_signature(shortcut):
        raise ValueError("Counterfactual must change the answer to the intended shortcut")
    world = f"ctor2_{family}_{index + 5:02d}"
    rows = []
    for condition in author.CONDITIONS:
        is_cf = condition.startswith("counterfactual")
        oracle = copy.deepcopy(cf if is_cf else original)
        question, facts, query = author.render(oracle, context, lang, condition.endswith("clean"))
        gold = answer_target(oracle, context, lang)
        lure = original_gold if is_cf else shortcut
        rows.append(
            {
                "case_id": "ctor2_" + sha(f"{world}|{condition}|{lang}".encode())[:16],
                "scenario_id": world,
                "split_group_id": world,
                "pair_id": world,
                "template_group_id": family + "_rule_v1",
                "family": family,
                "condition": condition,
                "presentation_variant": condition,
                "language": lang,
                "partition": "core",
                "split_role": "development",
                "response_format": "short_open_response",
                "evaluation_status": "not_run_open_response",
                "question": question,
                "atomic_facts": facts,
                "query": query,
                "semantic_regions": semantic_regions(question, facts, query),
                "oracle": oracle,
                "answer_spec": {
                    "kind": gold["type"],
                    "gold": copy.deepcopy(gold),
                    "lure": copy.deepcopy(lure),
                    "shortcut": copy.deepcopy(shortcut),
                },
                "shortcut_is_correct": is_cf,
                "mechanism_hypothesis": next(x[4] for x in v1.TYPES if x[0] == family),
                "semantic_edits": [],
                "counterfactual_edit": copy.deepcopy(edit),
                "generation_context": copy.deepcopy(context),
                "analysis_design": analysis_design(family, context),
                "source": {
                    "dataset_path": "scripts/cognitive_traps_open_response_expansion_20261103.py",
                    "case_id": f"{world}__{condition}",
                    "authored_specification_index": index,
                    "selection_uses_mcq_model_outputs": False,
                },
                "question_sha256": sha(question.encode()),
            }
        )
    return rows


def build_cases(lang):
    payload = json.loads((ROOT / V1_ROOT / lang / "core.json").read_text(encoding="utf-8"))
    old_by_family = defaultdict(list)
    for case in payload["cases"]:
        old_by_family[case["family"]].append(case)
    cases = []
    for family in FAMILIES:
        for old in old_by_family[family]:
            row = copy.deepcopy(old)
            row["analysis_design"] = analysis_design(family)
            row["semantic_regions"] = semantic_regions(
                row["question"], row["atomic_facts"], row["query"]
            )
            cases.append(row)
        for index in range(26):
            cases.extend(new_quartet(family, index, lang))
    return cases


def validate(cases_by_language):
    ids = set()
    for lang, cases in cases_by_language.items():
        if len(cases) != 1440 or len({x["scenario_id"] for x in cases}) != 360:
            raise ValueError("360 situation quartets required per language")
        if len({x["question"] for x in cases}) != 1440:
            raise ValueError("Duplicate full question within a language")
        if Counter(x["family"] for x in cases) != dict.fromkeys(FAMILIES, 120):
            raise ValueError("30 situation quartets required per family")
        grouped = defaultdict(dict)
        for row in cases:
            if row["case_id"] in ids:
                raise ValueError("Duplicate bilingual case ID")
            ids.add(row["case_id"])
            grouped[row["scenario_id"]][row["condition"]] = row
            target = v1.represent(oracle_answer(row["oracle"]), row["family"], "ko")
            if v1.target_signature(target) != v1.target_signature(row["answer_spec"]["gold"]):
                raise ValueError("Typed oracle disagrees with gold")
            if v1.target_signature(row["answer_spec"]["gold"]) == v1.target_signature(
                row["answer_spec"]["lure"]
            ):
                raise ValueError("Gold/lure collision")
            semantic_regions(row["question"], row["atomic_facts"], row["query"])
        for quartet in grouped.values():
            if set(quartet) != set(author.CONDITIONS):
                raise ValueError("Incomplete situation quartet")
            for prose, clean in (("trap", "clean"), ("counterfactual", "counterfactual_clean")):
                a, b = quartet[prose], quartet[clean]
                if any(
                    a[field] != b[field]
                    for field in ("oracle", "atomic_facts", "query", "answer_spec")
                ):
                    raise ValueError(
                        "Prose/clean contrast must preserve facts, question, and answers"
                    )
            a, b = quartet["trap"], quartet["counterfactual"]
            diffs = [
                (section, key)
                for section in ("facts", "query")
                for key in a["oracle"][section]
                if a["oracle"][section][key] != b["oracle"][section][key]
            ]
            if len(diffs) != 1:
                raise ValueError("Counterfactual must change exactly one typed field")
            if a["answer_spec"]["shortcut"] != b["answer_spec"]["gold"]:
                raise ValueError("Counterfactual must validate original shortcut")
            if (
                len({json.dumps(x["analysis_design"], sort_keys=True) for x in quartet.values()})
                != 1
            ):
                raise ValueError("Four conditions must share one analysis assignment")
        for family in FAMILIES:
            worlds = {x["scenario_id"]: x for x in cases if x["family"] == family}
            if Counter(x["analysis_design"]["analysis_split"] for x in worlds.values()) != {
                "feature_discovery": 18,
                "feature_validation": 6,
                "reserved_test": 6,
            }:
                raise ValueError("18/6/6 within-family situation split required")
        original = json.loads((ROOT / V1_ROOT / lang / "core.json").read_text(encoding="utf-8"))[
            "cases"
        ]
        by_id = {x["case_id"]: x for x in cases}
        for old in original:
            if any(by_id[old["case_id"]][key] != value for key, value in old.items()):
                raise ValueError("Every original v1 field must be preserved")
    en = {(x["scenario_id"], x["condition"]): x for x in cases_by_language["en"]}
    for ko in cases_by_language["ko"]:
        peer = en[ko["scenario_id"], ko["condition"]]
        if any(ko[k] != peer[k] for k in ("oracle", "analysis_design", "split_group_id")):
            raise ValueError("Bilingual semantics/analysis grouping mismatch")
        for role in ("gold", "lure", "shortcut"):
            if v1.target_signature(ko["answer_spec"][role]) != v1.target_signature(
                peer["answer_spec"][role]
            ):
                raise ValueError("Bilingual answer mismatch")


def payload(cases, lang, scope):
    return {
        "dataset_id": DATASET_ID,
        "name": NAME,
        "schema_version": "2.0",
        "language": lang,
        "scope": scope,
        "response_format": "short_open_response",
        "n_inputs": len(cases),
        "n_base_situations": len({x["scenario_id"] for x in cases}),
        "evaluation_status": "not_run_open_response",
        "cases": cases,
    }


def input_bytes(cases):
    return b"".join(
        (
            json.dumps({"case_id": x["case_id"], "messages": v1.messages(x)}, ensure_ascii=False)
            + "\n"
        ).encode()
        for x in cases
    )


def sample_markdown(cases, lang):
    world = next(x["scenario_id"] for x in cases if x["family"] == "work_rate")
    sample = [x for x in cases if x["scenario_id"] == world]
    lines = [
        f"# CT-OR: one work-rate situation, four conditions ({lang})",
        "",
        "연구자용 예시다. 모델에는 조건 이름·정답·지정 함정답을 보여주지 않는다.",
        "",
    ]
    for row in sample:
        lines += [
            f"## {row['condition']}",
            "",
            row["question"],
            "",
            f"- Gold: {row['answer_spec']['gold']['canonical']}",
            f"- Designated wrong answer: {row['answer_spec']['lure']['canonical']}",
            "",
        ]
    return ("\n".join(lines) + "\n").encode()


def review_html(cases):
    e = html.escape
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>CT-OR v2-30 situation browser</title><style>",
        "body{max-width:1100px;margin:32px auto;padding:0 16px;font:16px/1.6 system-ui}",
        "details{border:1px solid #ddd;border-radius:8px;padding:12px;margin:10px 0}",
        "summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;font:inherit}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}",
        "article{background:#f5f7fa;border-radius:6px;padding:14px}small{color:#555}",
        "</style><h1>CT-OR v2-30</h1><p>360 base situations · 1,440 English condition inputs. "
        "Researcher view with answers. All open-response behavior is unmeasured.</p>",
    ]
    for family, _group, korean, english, _hypothesis in v1.TYPES:
        rows = [x for x in cases if x["family"] == family]
        worlds = dict.fromkeys(x["scenario_id"] for x in rows)
        parts.append(f"<details><summary>{e(english)} / {e(korean)} — 30 situations</summary>")
        for world in worlds:
            quartet = [x for x in rows if x["scenario_id"] == world]
            design = quartet[0]["analysis_design"]
            parts.append(
                f"<details><summary>{e(world)} · {e(design['analysis_split'])}</summary>"
                f"<small>{e(design['material_group_id'])} · "
                f"{e(design['surface_style_id'])}</small><div class='grid'>"
            )
            for row in quartet:
                parts.append(
                    f"<article><b>{e(row['condition'])}</b><pre>{e(row['question'])}</pre>"
                    f"<p>Gold: {e(row['answer_spec']['gold']['canonical'])}<br>"
                    f"Lure: {e(row['answer_spec']['lure']['canonical'])}</p></article>"
                )
            parts.append("</div></details>")
        parts.append("</details>")
    return ("".join(parts) + "</html>\n").encode()


def build_outputs():
    source_hashes = {p: sha((ROOT / p).read_bytes()) for p in SOURCE_PATHS}
    cases_by_language = {lang: build_cases(lang) for lang in ("en", "ko")}
    validate(cases_by_language)
    outputs = {}
    for lang, cases in cases_by_language.items():
        outputs[f"{lang}/core.json"] = v1.json_bytes(payload(cases, lang, "complete_30_per_family"))
        outputs[f"{lang}/core_inputs.jsonl"] = input_bytes(cases)
        outputs[f"{lang}/core_responses.csv"] = v1.csv_bytes(
            [{"case_id": x["case_id"], "question": x["question"], "response": ""} for x in cases],
            ["case_id", "question", "response"],
        )
        keys = [
            {
                "case_id": x["case_id"],
                "scenario_id": x["scenario_id"],
                "family": x["family"],
                "condition": x["condition"],
                "analysis_split": x["analysis_design"]["analysis_split"],
                "gold": x["answer_spec"]["gold"]["canonical"],
                "lure": x["answer_spec"]["lure"]["canonical"],
                "shortcut": x["answer_spec"]["shortcut"]["canonical"],
            }
            for x in cases
        ]
        outputs[f"{lang}/answer_key.csv"] = v1.csv_bytes(keys, list(keys[0]))
        for family in FAMILIES:
            rows = [x for x in cases if x["family"] == family]
            outputs[f"{lang}/by_type/{family}.json"] = v1.json_bytes(payload(rows, lang, family))
            outputs[f"{lang}/by_type/{family}_inputs.jsonl"] = input_bytes(rows)
        outputs[f"sample_work_rate_01.{lang}.md"] = sample_markdown(cases, lang)
    english = cases_by_language["en"]
    inventory = []
    for world in dict.fromkeys(x["scenario_id"] for x in english):
        rows = [x for x in english if x["scenario_id"] == world]
        base, cf = rows[0], next(x for x in rows if x["condition"] == "counterfactual")
        inventory.append(
            {
                "scenario_id": world,
                "family": base["family"],
                **{
                    k: base["analysis_design"][k]
                    for k in ("origin", "analysis_split", "material_group_id", "surface_style_id")
                },
                "n_conditions": 4,
                "n_languages": 2,
                "original_gold": base["answer_spec"]["gold"]["canonical"],
                "original_lure": base["answer_spec"]["lure"]["canonical"],
                "cf_gold": cf["answer_spec"]["gold"]["canonical"],
            }
        )
    outputs["situation_inventory.csv"] = v1.csv_bytes(inventory, list(inventory[0]))
    split_index = {
        split: {
            "scenario_ids": [x["scenario_id"] for x in inventory if x["analysis_split"] == split],
            "case_ids_by_language": {
                lang: [
                    x["case_id"] for x in cases if x["analysis_design"]["analysis_split"] == split
                ]
                for lang, cases in cases_by_language.items()
            },
        }
        for split in SPLITS
    }
    outputs["analysis_split_index.json"] = v1.json_bytes(split_index)
    outputs["review.en.html"] = review_html(english)
    taxonomy = [
        {
            "family": f,
            "name_ko": ko,
            "name_en": en,
            "group_ko": group,
            "target_error_ko": hypothesis,
            "n_base_situations": 30,
            "n_inputs_per_language": 120,
            "n_retained_v1_situations": 4,
            "n_new_situations": 26,
            "n_new_material_groups": 6,
            "planned_situation_split": {"discovery": 18, "validation": 6, "test": 6},
        }
        for f, group, ko, en, hypothesis in v1.TYPES
    ]
    outputs["taxonomy.json"] = v1.json_bytes({"name": NAME, "types": taxonomy})
    outputs["analysis_plan.json"] = v1.json_bytes(
        {
            "status": "proposed_before_new_model_responses",
            "model_calls": 0,
            "primary_unit": "base_situation",
            "n_units_per_family": 30,
            "split_unit": "material_group_with_bilingual_condition_quartet_kept_together",
            "planned_units_per_family": {
                "feature_discovery": 18,
                "feature_validation": 6,
                "reserved_test": 6,
            },
            "discovery": (
                "Choose candidate features, layers, token regions and thresholds only here."
            ),
            "validation": (
                "Freeze a small candidate list and thresholds before looking at reserved test."
            ),
            "test": "Report all reserved situations and clean eligibility, including failures.",
            "comparisons": [
                "within_family_trap_vs_clean",
                "within_family_trap_vs_counterfactual",
                "prose_vs_list_format_negative_control",
                "answer_identity_negative_control",
                "error_vs_correct_within_prose",
                "other_family_specificity_comparison",
            ],
            "token_regions": ["atomic_facts", "target_query", "pre_final_answer"],
            "statistics": (
                "Aggregate within situation; bootstrap or permute situations, not tokens."
            ),
            "many_features": (
                "All-layer/SAE feature search is discovery; reserve validation for selection."
            ),
            "confounds": [
                "list markers",
                "shared question templates",
                "answer identity",
                "sentence length",
                "token count",
                "reasoning length",
                "logical families often have undetermined as original gold",
            ],
            "limitations": [
                "30 situations is an exploratory budget, not a power calculation.",
                "Conditions and translations do not increase independent situation count.",
                "Six new material groups vary content within one canonical rule per family.",
                "No feature activation or causal effect has been measured in this build.",
                "Reserved test is a planned public partition, not a sealed benchmark.",
                "Do not tune held-out situations to produce desired errors.",
            ],
            "causal_followup": (
                "After replication, compare feature interventions with matched random controls."
            ),
            "sources": [
                "https://www.transformer-circuits.pub/2024/scaling-monosemanticity/index.html",
                "https://arxiv.org/abs/2405.08366v3",
            ],
        }
    )
    readme = f"""# {NAME}

**기본 상황 360개** = 12유형 × 유형별30개. **조건별 입력은 언어당1,440개**다.
영어와 한국어는 같은360상황의 대응본이며 2,880개의 독립 상황이 아니다.
각 상황의 trap/clean/counterfactual/counterfactual_clean 네 조건은 한 묶음이다.

유형마다 기존4개를 유지하고 새26개를 추가했다. 기존 모든 문항 필드·정답·본문·ID를
보존하고 분석 배정/문자 span만 덧붙였다. 이전 데이터와 결과 파일은 수정하지 않았다.
추가26개는 여섯 소재군(4/4/6/6/3/3개)과 세 질문 표현을 쓴다. 수치 변화와 함께
대상·인물·상황·질문 표현을 바꾸되 같은 유형의 기본 규칙은 유지한다.
이는30개의 독립 추론 규칙을 만든다는 뜻은 아니다.

## 유형

| 유형 | 기본 상황 | 기존+신규 | 조건별 입력/언어 |
| --- | ---: | --- | ---: |
"""
    for _f, _g, ko, _en, _h in v1.TYPES:
        readme += f"| {ko} | 30 | 4+26 | 120 |\n"
    readme += """
## 네 조건의 실제 샘플

`sample_work_rate_01.en.md`와 `.ko.md`는 기존 작업률 한 상황의 네 조건을
정확한 본문과 정답으로 보여준다. 연구자용 예시이므로 정답이 들어 있다.
`review.en.html`에서12유형→30상황→네 조건을 펼쳐 볼 수 있다.
모델에는 `en/core_inputs.jsonl` 또는 유형별 `*_inputs.jsonl` 한 행의 messages만
보낸다. 한 요청에 한 문제를 독립적으로 넣으며 정답·조건·유형은 보내지 않는다.

## 유형별 feature 분석을 위한 사전 배정

유형마다 탐색18상황·검증6상황·최종확인6상황을 배정했다. 기존4개는 모두 탐색에
들어간다. 새 소재군1–3은 탐색,4는 검증,5–6은 최종확인에 배정해 같은 소재군이
배정을 넘지 않도록 했다. 세 질문 표현은 새 소재군마다 모두 등장한다.
같은 상황의 조건·번역은 항상 함께 배정한다. `analysis_split_index.json`은
중복 데이터 파일이 아니라 본편 ID의 부분집합 색인이다.
새 소재에서도 유형별 후보가 유지되는지 보는 제안이며 사전 봉인된 평가셋은 아니다.

목록 형식에 반응한 feature를 함정 feature로 부르지 않도록 서술형끼리의
trap/반사실 비교와 정답 표현·형식 대조를 함께 쓴다. 논리 유형의 원문 정답이
주로 '판단 불가'라는 점도 통제해야 한다. feature·층·토큰·임계값 선택은 탐색에서만
하고, 검증 후 고정하여 최종확인에 적용한다. 토큰 수를 독립 표본 수로 세지 않는다.
30상황은 탐색을 시작하기 위한 수이며 충분한 오류 쌍이나 통계적 검정력을 보장하지 않는다.
자세한 비교·한계·근거 문헌은 `analysis_plan.json`에 있다.

## 파일·상태

- `en/core.json`, `ko/core.json`: 연구자용 전체본, 언어당1,440행.
- `en/by_type/*.json`, `ko/by_type/*.json`: 유형별120입력 부분집합. 본편에 더하지 않는다.
- `*_inputs.jsonl`: 정답을 숨긴 독립 채팅 입력.
- `core_responses.csv`: 빈 응답 양식. `answer_key.csv`는 연구자용.
- `situation_inventory.csv`: 기본360상황의 소재군·분석 배정·정답 인덱스.
- `taxonomy.json`, `analysis_plan.json`: 유형 및 후속 분석 설계.

현재 모든 문항은 not_run_open_response다. 새 모델/SAE/사람 실험은 수행하지 않았다.
기존 객관식 관측값이나 이전에 발견한 안정 상황을 새 주관식 성공으로 이월하지 않는다.
기존 주관식 v1의 별도 개발246입력은 원위치에 보존하고 본편30상황에 섞지 않았다.

## 재생성

```text
python scripts/build_cognitive_traps_open_response_30_20261103.py
python scripts/build_cognitive_traps_open_response_30_20261103.py --check
```

응답은 기존 score_cognitive_traps_open_response_20261103.py로 채점할 수 있다.
숫자·명시된 단위·등록 별칭만 보수적으로 자동 채점하고 낯선 자유서술은 수동 검토한다.
"""
    outputs["README.ko.md"] = readme.encode()
    manifest = {
        "dataset_id": DATASET_ID,
        "name": NAME,
        "n_families": 12,
        "n_base_situations": 360,
        "n_situations_per_family": 30,
        "n_condition_inputs_per_language": 1440,
        "n_languages": 2,
        "n_retained_base_situations": 48,
        "n_new_base_situations": 312,
        "evaluation_status": "not_run_open_response",
        "model_calls": 0,
        "source_files_sha256": source_hashes,
        "builder_sha256": sha(Path(__file__).read_bytes()),
        "output_files_sha256": {path: sha(data) for path, data in outputs.items()},
        "counts_by_language": {
            lang: {
                "n_inputs": len(cases),
                "n_unique_questions": len({x["question"] for x in cases}),
                "by_family": dict(Counter(x["family"] for x in cases)),
                "by_analysis_split": dict(
                    Counter(x["analysis_design"]["analysis_split"] for x in cases)
                ),
            }
            for lang, cases in cases_by_language.items()
        },
    }
    outputs["manifest.json"] = v1.json_bytes(manifest)
    if any(sha((ROOT / p).read_bytes()) != expected for p, expected in source_hashes.items()):
        raise ValueError("A protected input changed during the build")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build_outputs()
    changed = []
    for path, data in outputs.items():
        destination = args.output / path
        if args.check:
            if not destination.is_file() or destination.read_bytes() != data:
                changed.append(path)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    print(
        json.dumps(
            {
                "status": "mismatch" if changed else "verified" if args.check else "written",
                "n_files": len(outputs),
                "changed": changed,
                "n_base_situations": 360,
                "n_inputs_per_language": 1440,
                "model_calls": 0,
            }
        )
    )
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())

"""Publish the 2026-08-30 CRT research plan and append experiment results.

Usage:
    uv run python scripts/publish_notion_2026_08_30.py --dry-run
    uv run python scripts/publish_notion_2026_08_30.py
    uv run python scripts/publish_notion_2026_08_30.py \
        --page-id PAGE_ID --run-dir results/runs/RUN_DIR
    uv run python scripts/publish_notion_2026_08_30.py \
        --append-final-results --page-id PAGE_ID --dry-run
    uv run python scripts/publish_notion_2026_08_30.py \
        --append-final-results --page-id PAGE_ID
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from publish_notion_2026_08_23 import (
    NOTION_API,
    PARENT_PAGE_ID,
    block,
    callout,
    code_block,
    request,
    rich,
    table,
)

ROOT = Path(__file__).resolve().parents[1]
TITLE = "2026-08-30 · CRT 연구 추천 진행 순서"
FINAL_FULL_REPORT = ROOT / "results" / "canonical_traps_final" / "qwen_reasoning_gap_20260830.json"
FINAL_SMOKE_REPORT = (
    ROOT / "results" / "canonical_traps_final" / "qwen_reasoning_gap_4096_smoke_20260830.json"
)
FINAL_RESULT_MARKER = "crt-final-result-2026-08-30-v1"
COHORT_REPORT = ROOT / "results" / "canonical_traps_final" / "outcome_gated_cohorts_20260830.json"
COHORT_RESULT_MARKER = "crt-outcome-gated-cohorts-2026-08-31-v1"


def initial_blocks() -> list[dict[str, Any]]:
    return [
        callout(
            "결론: 1·2단계 행동 현상은 확보 가능하지만, 단일 SAE feature 억제와 다른 "
            "벤치마크 전이는 아직 증거가 없다. 먼저 27B canonical 데이터에서 thinking "
            "off/on 차이를 확정하고, 결과를 보고 다음 실험을 한 단계씩 결정한다.",
            "🧭",
        ),
        block("heading_2", "최종적으로 만들고 싶은 이야기"),
        block("numbered_list_item", "생각 과정 텍스트가 없을 때 모델이 CRT 함정답을 고른다."),
        block("numbered_list_item", "thinking 모드에서는 생각 토큰을 쓰고 정답으로 회복한다."),
        block(
            "numbered_list_item",
            "함정답을 지지하는 내부 방향을 억제하면 생각 과정 출력 없이 정답을 고른다.",
        ),
        block(
            "numbered_list_item",
            "같은 개입이 비슷한 인지 함정 문제로 전이되고 일반 성능은 해치지 않는다.",
        ),
        callout(
            "표현 주의: '내부 추론이 없다'고 증명할 수는 없다. 논문에서는 'visible CoT 또는 "
            "생각 과정 텍스트를 출력하지 않는다'고 표현한다.",
            "✍️",
        ),
        block("heading_2", "현재 위치"),
        table(
            ["목표", "현재 증거", "판정"],
            [
                ["thinking off → 함정답", "2B에서 함정률 55~63%; 27B canonical 37.5%", "확보 가능"],
                ["thinking on → 정답", "2B 정답률 +33~50%p", "행동 차이 확보"],
                ["steering → 무CoT 정답", "최신 단일 latent·1차원 방향 모두 재현 실패", "미확보"],
                ["다른 benchmark 향상", "실행 결과 없음", "미확보"],
            ],
        ),
        block("heading_2", "추천 진행 순서"),
        block("heading_3", "1. 27B canonical thinking off/on 확인 — 오늘 시작"),
        block(
            "paragraph",
            "기존 SAE와 정확히 같은 Qwen3.5-27B에서 64개 canonical trap을 두 모드로 실행한다. "
            "최종 답은 정답/함정답 중 하나로 제한하여 형식 오류를 제거한다.",
        ),
        code_block(
            "config: experiments/configs/00_canon_reasoning_gap_27b.toml\n"
            "model: Qwen/Qwen3.5-27B\n"
            "cases: canonical_traps_v1, 64\n"
            "modes: thinking off / thinking on\n"
            "seed: 42\n"
            "thinking budget: 최대 2,048 tokens"
        ),
        table(
            ["1차 합격 기준", "기준"],
            [
                ["함정 현상", "thinking-off 함정률 ≥ 25%"],
                ["reasoning gap", "thinking-on 정확도 상승 ≥ 25%p"],
                ["회복", "thinking-on 정확도 ≥ 90%"],
                ["프로토콜", "thinking 완료율과 2,048-token 도달률을 함께 보고"],
            ],
        ),
        block("heading_3", "2. 결과를 보고 데이터 품질 보강"),
        block(
            "paragraph",
            "문항 수를 무작정 늘리지 않는다. 같은 문제를 함정 단서가 강한 버전, 단서를 "
            "전경화한 버전, 원본 문제, 중립 통제로 짝지어 만든다. 새 seed는 feature 선택에 "
            "쓰지 않는 최종 확인 세트로 동결한다.",
        ),
        block("heading_3", "3. feature 검색 전에 원인 위치 찾기"),
        block(
            "paragraph",
            "함정 문장과 정상 문장의 내부 상태를 층·토큰 위치별로 바꿔 넣어 실제로 답이 "
            "뒤집히는 위치를 찾는다. 답이 움직이는 위치가 확인된 뒤에만 방향을 추출한다.",
        ),
        block("heading_3", "4. 단일 latent 대신 작은 feature 묶음 비교"),
        block(
            "paragraph",
            "1개 feature뿐 아니라 2·4·8차원의 작은 방향 공간과 여러 SAE feature 묶음을 "
            "비교한다. steering 세기는 validation에서 한 번 정하고 test에서는 다시 맞추지 않는다.",
        ),
        block("heading_3", "5. 관련 과제로 전이 검증"),
        block(
            "paragraph",
            "같은 방향과 같은 세기를 그대로 verbal CRT, semantic illusion, base-rate 오류 등에 "
            "적용한다. 관련 함정 과제는 좋아지고 중립·일반 과제는 유지되는 '선택적 전이'를 "
            "목표로 한다. 모든 벤치마크 향상을 목표로 하지는 않는다.",
        ),
        block("heading_2", "Iteration 운영 규칙"),
        table(
            ["1차 결과", "다음 행동"],
            [
                ["세 기준 모두 통과", "27B 유지 → 층·토큰 causal localization"],
                ["함정은 있으나 gap이 작음", "실패 문항을 분석해 paired dataset 보강"],
                ["thinking이 자주 2,048 token에 걸림", "예산/종료 프로토콜부터 수정 후 재실행"],
                ["함정 자체가 약함", "2B exact-checkpoint SAE 또는 새 canonical seed 경로 검토"],
            ],
        ),
        callout(
            "각 iteration은 행동 현상 → 인과 위치 → steering → 전이 순서를 지킨다. 앞 게이트가 "
            "실패하면 뒤 단계의 SAE 검색을 늘리지 않고, 실패 원인을 먼저 고친다.",
            "🔁",
        ),
        block("heading_2", "1차 실험 상태"),
        callout("2026-08-30: 설정 검증 완료. Colab G4에서 실행 시작.", "🟡"),
    ]


def load_run(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    artifacts = run_dir / "artifacts"
    return (
        json.loads((artifacts / "summary.json").read_text(encoding="utf-8")),
        json.loads((artifacts / "responses.json").read_text(encoding="utf-8")),
        json.loads((artifacts / "manifest.json").read_text(encoding="utf-8")),
    )


def result_blocks(run_dir: Path) -> list[dict[str, Any]]:
    summary, responses, manifest = load_run(run_dir)
    by_mode = {row["mode"]: row for row in summary}
    off = by_mode["non_thinking"]
    on = by_mode["thinking"]

    paired: dict[str, dict[str, str]] = {}
    for row in responses:
        paired.setdefault(row["case_id"], {})[row["mode"]] = row["answer_label"]
    lure_to_correct = sum(
        arms.get("non_thinking") == "lure" and arms.get("thinking") == "correct"
        for arms in paired.values()
    )
    correct_to_lure = sum(
        arms.get("non_thinking") == "correct" and arms.get("thinking") == "lure"
        for arms in paired.values()
    )
    thinking_rows = [row for row in responses if row["mode"] == "thinking"]
    completed = sum(row.get("thinking_completed") is True for row in thinking_rows)
    capped = sum(row.get("hit_max_tokens") is True for row in thinking_rows)
    gap = float(on["accuracy"]) - float(off["accuracy"])
    passes = {
        "trap": float(off["lure_rate"]) >= 0.25,
        "gap": gap >= 0.25,
        "recovery": float(on["accuracy"]) >= 0.90,
    }
    verdict = (
        "GO — causal localization으로 진행"
        if all(passes.values())
        else "부분 통과 — 문항별 분석 후 재설계"
    )

    return [
        block("heading_2", "1차 실험 결과"),
        callout(verdict, "🟢" if all(passes.values()) else "🟠"),
        table(
            ["모드", "정답", "함정답", "정답률", "함정률"],
            [
                [
                    "thinking off",
                    f"{off['correct']}/{off['total']}",
                    f"{off['lure']}/{off['total']}",
                    f"{100 * off['accuracy']:.1f}%",
                    f"{100 * off['lure_rate']:.1f}%",
                ],
                [
                    "thinking on",
                    f"{on['correct']}/{on['total']}",
                    f"{on['lure']}/{on['total']}",
                    f"{100 * on['accuracy']:.1f}%",
                    f"{100 * on['lure_rate']:.1f}%",
                ],
            ],
        ),
        block(
            "paragraph",
            f"정답률 차이: {100 * gap:+.1f}%p. 함정→정답 {lure_to_correct}개, "
            f"정답→함정 {correct_to_lure}개.",
        ),
        block(
            "paragraph",
            f"thinking 완료 {completed}/{len(thinking_rows)}, 2,048-token 상한 도달 "
            f"{capped}/{len(thinking_rows)}. 총 실행 시간 "
            f"{manifest.get('elapsed_seconds', '—')}초.",
        ),
        table(
            ["게이트", "관측", "통과"],
            [
                [
                    "off 함정률 ≥25%",
                    f"{100 * off['lure_rate']:.1f}%",
                    "예" if passes["trap"] else "아니오",
                ],
                ["정답률 gap ≥25%p", f"{100 * gap:+.1f}%p", "예" if passes["gap"] else "아니오"],
                [
                    "on 정답률 ≥90%",
                    f"{100 * on['accuracy']:.1f}%",
                    "예" if passes["recovery"] else "아니오",
                ],
            ],
        ),
        code_block(str(run_dir.relative_to(ROOT)).replace("\\", "/")),
    ]


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"report not found: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    required = {"mode_status_condition", "paired_off_to_on", "thinking_quality"}
    missing = required - report.keys()
    if missing:
        raise ValueError(f"report {path} is missing keys: {sorted(missing)}")
    return report


def one_row(rows: list[dict[str, Any]], **wanted: Any) -> dict[str, Any]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in wanted.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {wanted}, found {len(matches)}")
    return matches[0]


def pct(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def pp(value: float) -> str:
    return f"{100 * float(value):+.1f}%p"


def answer_name(label: str) -> str:
    return {"correct": "정답", "lure": "함정답"}.get(label, label)


def matched_pair_stats(pairs: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "n": len(pairs),
        "off_correct": sum(row["off_label"] == "correct" for row in pairs),
        "on_correct": sum(row["on_label"] == "correct" for row in pairs),
        "improved": sum(row["transition"] == "lure_to_correct" for row in pairs),
        "regressed": sum(row["transition"] == "correct_to_lure" for row in pairs),
        "completed": sum(row.get("on_thinking_completed") is True for row in pairs),
        "capped": sum(row.get("on_hit_max_tokens") is True for row in pairs),
    }


def final_result_blocks(full_path: Path, smoke_path: Path) -> list[dict[str, Any]]:
    full = load_report(full_path)
    smoke = load_report(smoke_path)
    aggregate_rows = full["mode_status_condition"]
    paired_rows = full["paired_off_to_on"]["cells"]
    quality_rows = full["thinking_quality"]["cells"]

    conditions = [
        ("all", "전체"),
        ("modified", "수정 문항"),
        ("backgrounded", "함정 단서가 뒤에 있는 문항"),
        ("focused", "핵심 단서를 앞에 둔 문항"),
        ("original", "원본 문항"),
    ]
    result_rows: list[list[str]] = []
    for condition, label in conditions:
        off = one_row(
            aggregate_rows,
            mode="non_thinking",
            status="all",
            condition=condition,
        )
        on = one_row(
            aggregate_rows,
            mode="thinking",
            status="all",
            condition=condition,
        )
        paired = one_row(paired_rows, status="all", condition=condition)
        result_rows.append(
            [
                f"{label} ({off['n']})",
                f"정답 {pct(off['accuracy'])} · 함정 {pct(off['lure_rate'])}",
                f"정답 {pct(on['accuracy'])} · 함정 {pct(on['lure_rate'])}",
                pp(float(on["accuracy"]) - float(off["accuracy"])),
                f"함정→정답 {paired['n_improved']} · 반대 {paired['n_regressed']}",
            ]
        )

    all_off = one_row(
        aggregate_rows,
        mode="non_thinking",
        status="all",
        condition="all",
    )
    all_on = one_row(
        aggregate_rows,
        mode="thinking",
        status="all",
        condition="all",
    )
    all_pair = one_row(paired_rows, status="all", condition="all")
    all_quality = one_row(
        quality_rows,
        mode="thinking",
        status="all",
        condition="all",
    )
    modified_off = one_row(
        aggregate_rows,
        mode="non_thinking",
        status="all",
        condition="modified",
    )
    modified_on = one_row(
        aggregate_rows,
        mode="thinking",
        status="all",
        condition="modified",
    )
    modified_quality = one_row(
        quality_rows,
        mode="thinking",
        status="all",
        condition="modified",
    )
    modified_pair = one_row(paired_rows, status="all", condition="modified")
    overall_gap = float(all_on["accuracy"]) - float(all_off["accuracy"])
    modified_gap = float(modified_on["accuracy"]) - float(modified_off["accuracy"])
    gate_passes = {
        "trap": float(modified_off["lure_rate"]) >= 0.25,
        "gap": modified_gap >= 0.25,
        "recovery": float(modified_on["accuracy"]) >= 0.90,
    }

    full_pairs = full["paired_off_to_on"]["pairs"]
    smoke_pairs = smoke["paired_off_to_on"]["pairs"]
    full_by_key = {(row["model"], row["seed"], row["case_id"]): row for row in full_pairs}
    matched_full: list[dict[str, Any]] = []
    comparison_rows: list[list[str]] = []
    off_mismatches = 0
    for smoke_row in smoke_pairs:
        key = (smoke_row["model"], smoke_row["seed"], smoke_row["case_id"])
        if key not in full_by_key:
            raise ValueError(f"smoke pair is missing from full report: {key}")
        full_row = full_by_key[key]
        matched_full.append(full_row)
        off_mismatches += full_row["off_label"] != smoke_row["off_label"]
        changed = (
            "같음"
            if full_row["on_label"] == smoke_row["on_label"]
            else f"{answer_name(full_row['on_label'])}→{answer_name(smoke_row['on_label'])}"
        )
        comparison_rows.append(
            [
                smoke_row["case_id"],
                {
                    "backgrounded": "단서 뒤",
                    "focused": "단서 앞",
                    "original": "원본",
                }.get(smoke_row["condition"], smoke_row["condition"]),
                answer_name(smoke_row["off_label"]),
                answer_name(full_row["on_label"]),
                answer_name(smoke_row["on_label"]),
                changed,
            ]
        )
    if len(smoke_pairs) != 7:
        raise ValueError(f"expected the 7-case smoke report, found {len(smoke_pairs)} pairs")

    full_matched_stats = matched_pair_stats(matched_full)
    smoke_stats = matched_pair_stats(smoke_pairs)

    completed = int(all_quality["thinking_completed"])
    capped = int(all_quality["hit_max_tokens"])
    n_thinking = int(all_quality["n"])
    overall_verdict = (
        "1단계 행동 현상은 확보했다. 연구 대상인 수정 문항은 함정·정답률 상승 게이트를 "
        "통과했지만, thinking-on 90%와 reasoning 자연 종료는 아직 미달이다."
    )

    return [
        block("heading_2", "최종 결과 — 27B canonical thinking off/on"),
        callout(overall_verdict, "🟠"),
        block(
            "paragraph",
            "쉬운 요약: 생각 과정을 켜면 함정 단서를 넣은 수정 문항의 정답률이 분명히 "
            "올랐다. 그래서 다음 원인 탐색에 쓸 행동 대비는 생겼다. 다만 thinking 대부분이 "
            "토큰 제한에서 잘려, 현재 수치만으로 '생각을 끝내면 해결된다'고 말할 수는 없다.",
        ),
        block("heading_3", "전체 64개와 문항 종류별 결과"),
        table(
            ["문항 묶음", "thinking off", "thinking on", "정답률 변화", "답이 바뀐 수"],
            result_rows,
        ),
        block(
            "paragraph",
            f"전체에서는 정답률이 {pct(all_off['accuracy'])}→{pct(all_on['accuracy'])} "
            f"({pp(overall_gap)})로 올랐다. 같은 문항끼리 보면 함정→정답 "
            f"{all_pair['n_improved']}개, 정답→함정 {all_pair['n_regressed']}개였다. "
            f"대응표본 McNemar exact p={all_pair['mcnemar_exact_p']:.6f}.",
        ),
        callout(
            "핵심은 수정 문항 46개다. 여기서는 정답률이 50.0%→82.6%(+32.6%p)로 "
            f"올랐고 15개가 함정답에서 정답으로 바뀌었으며 반대 변화는 없었다 "
            f"(짝지은 정확 검정 p={modified_pair['mcnemar_exact_p']:.6f}). 반면 원본 "
            "18개는 thinking off에서도 이미 94.4%라 개선 여지가 거의 없었다.",
            "🔎",
        ),
        block("heading_3", "처음 정한 게이트 판정 — 수정 문항 46개가 주 분석"),
        table(
            ["게이트", "전체 64개", "수정 46개", "판정", "쉬운 뜻"],
            [
                [
                    "off 함정률 ≥25%",
                    pct(all_off["lure_rate"]),
                    pct(modified_off["lure_rate"]),
                    "통과" if gate_passes["trap"] else "실패",
                    "생각을 끄면 함정에 빠지는 현상은 있음",
                ],
                [
                    "정답률 상승 ≥25%p",
                    pp(overall_gap),
                    pp(modified_gap),
                    "통과" if gate_passes["gap"] else "실패",
                    "쉬운 원본을 섞으면 효과가 작아져 주 분석과 통제를 분리",
                ],
                [
                    "thinking-on 정답률 ≥90%",
                    pct(all_on["accuracy"]),
                    pct(modified_on["accuracy"]),
                    "통과" if gate_passes["recovery"] else "실패",
                    "수정 문항 기준 목표보다 7.4%p 낮음",
                ],
                [
                    "thinking 프로토콜",
                    f"자연 종료 {completed}/{n_thinking} · 상한 도달 {capped}/{n_thinking}",
                    f"자연 종료 {modified_quality['thinking_completed']}/46 · "
                    f"상한 도달 {modified_quality['hit_max_tokens']}/46",
                    "주의",
                    "대부분의 생각 과정이 2,048토큰에서 잘림",
                ],
            ],
        ),
        block("heading_3", "4,096-token smoke — 같은 7개와 직접 비교"),
        table(
            ["실행", "off 정답", "on 정답", "정답률 변화", "자연 종료", "상한 도달"],
            [
                [
                    "2,048 full 중 같은 7개",
                    f"{full_matched_stats['off_correct']}/7",
                    f"{full_matched_stats['on_correct']}/7",
                    pp((full_matched_stats["on_correct"] - full_matched_stats["off_correct"]) / 7),
                    f"{full_matched_stats['completed']}/7",
                    f"{full_matched_stats['capped']}/7",
                ],
                [
                    "4,096 smoke 같은 7개",
                    f"{smoke_stats['off_correct']}/7",
                    f"{smoke_stats['on_correct']}/7",
                    pp((smoke_stats["on_correct"] - smoke_stats["off_correct"]) / 7),
                    f"{smoke_stats['completed']}/7",
                    f"{smoke_stats['capped']}/7",
                ],
            ],
        ),
        table(
            ["문항 ID", "종류", "off", "2,048 on", "4,096 on", "변화"],
            comparison_rows,
        ),
        callout(
            f"같은 7개에서 off 답 불일치가 {off_mismatches}개였고, thinking-on 정답은 "
            f"{full_matched_stats['on_correct']}/7→{smoke_stats['on_correct']}/7로 1개 "
            "늘었다. 독립 검산에서 2,048 reasoning은 4,096 reasoning의 정확한 앞부분과 "
            "일치해, 이 변화는 추가 thinking 길이의 효과와 맞는다. 그러나 자연 종료는 "
            "여전히 1/7, 상한 도달도 6/7이라 예산만 늘려서는 프로토콜 문제가 해결되지 않았다.",
            "🧪",
        ),
        block("heading_3", "이 결과의 중요한 한계"),
        callout(
            "현재 실험은 일반적인 자유 답변이 아니다. 모델의 thinking이 제한 안에 끝나지 "
            "않으면 reasoning을 2,048 또는 4,096토큰에서 자르고 </think>를 붙인 뒤, 정답과 "
            "함정답 중 하나를 강제로 고르게 한다. 따라서 상한에 걸린 사례의 답은 '생각을 "
            "끝낸 뒤 낸 답'이 아니라 '잘린 생각 뒤 강제로 낸 답'이다. 이 프로토콜로는 "
            "reasoning token이 충분하면 정답이라는 주장을 아직 확정할 수 없다.",
            "⚠️",
        ),
        block("heading_3", "추천하는 다음 iteration"),
        block(
            "numbered_list_item",
            "수정 문항을 역할별로 나눈다. off=함정·on=정답 문항은 원인 탐색용 양성 집합, "
            "두 모드 모두 함정인 문항은 어려운 실패 통제, 원본은 성능 보존 통제로 둔다. "
            "정답 기준이 애매한 문항은 핵심 수치에서 제외한다.",
        ),
        block(
            "numbered_list_item",
            "작은 개발 세트에서는 자유 답변으로 thinking이 자연스럽게 끝나는지 확인한다. "
            "4,096→8,192로 상한만 늘리기보다 짧게 검산하도록 프롬프트를 다듬고, 상한에 "
            "걸린 응답은 강제 답변 결과와 별도로 실패로 기록한다.",
        ),
        block(
            "numbered_list_item",
            "문항 선택에 쓰지 않은 새 seed와 새 표현을 최종 확인 세트로 미리 동결한다. "
            "그 뒤 양성 집합과 어려운 통제를 함께 보며 어느 층·토큰 위치를 바꿀 때 답이 "
            "뒤집히는지 탐색한다. 이 위치 탐색은 당장은 exploratory로 표시한다.",
        ),
        block(
            "numbered_list_item",
            "위치가 잡히고 새 확인 세트에서도 행동 gap이 재현된 뒤, 단일 SAE feature와 "
            "2·4·8차원 작은 방향·feature 묶음을 비교한다. 관련 CRT와 semantic illusion은 "
            "같은 세기를 그대로 쓰는 전이 시험으로 남겨 둔다.",
        ),
        code_block(
            f"full report: {full_path.relative_to(ROOT).as_posix()}\n"
            f"4096 smoke: {smoke_path.relative_to(ROOT).as_posix()}\n"
            f"result marker: {FINAL_RESULT_MARKER}"
        ),
    ]


def cohort_screening_blocks(report_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    behavior = summary["behavior_only"]
    gated = summary["cohorts"]
    quality = summary["rescue_reasoning_quality"]
    causal = report["readiness"]["causal_localization"]
    sae = report["readiness"]["sae_feature_search"]
    switch_ids = ", ".join(row["pair_id"] for row in report["strict_surface_switches"])

    return [
        block("heading_2", "2026-08-31 업데이트 — 행동 기준 데이터 선별기"),
        callout(
            "결론: 현재 v1은 탐색용으로만 사용한다. 실제 행동과 margin을 함께 만족하는 "
            "최소 전환쌍이 부족하므로, 원인 위치 탐색과 SAE feature 재검색은 보류한다.",
            "🧹",
        ),
        table(
            ["코호트", "행동만 적용", "margin까지 적용", "현재 역할"],
            [
                [
                    "rescue",
                    f"{behavior['rescue']['surfaces']} surfaces",
                    f"{gated['rescue']['surfaces']} surfaces / {gated['rescue']['seeds']} seeds",
                    "원인 탐색 양성 후보",
                ],
                [
                    "persistent",
                    f"{behavior['persistent']['surfaces']} surfaces",
                    f"{gated['persistent']['surfaces']} surfaces / "
                    f"{gated['persistent']['seeds']} seeds",
                    "어려운 외부 통제",
                ],
                [
                    "clean",
                    f"{behavior['clean']['surfaces']} surfaces",
                    f"{gated['clean']['surfaces']} surfaces / {gated['clean']['seeds']} seeds",
                    "부작용 확인 통제",
                ],
                [
                    "boundary",
                    f"{behavior['boundary']['surfaces']} surfaces",
                    f"{gated['boundary']['surfaces']} surfaces / "
                    f"{gated['boundary']['seeds']} seeds",
                    "학습·선택에서 제외",
                ],
            ],
        ),
        block(
            "paragraph",
            f"backgrounded→focused 행동 전환은 {summary['behavior_surface_switches']}쌍, "
            f"margin까지 맞는 엄격 전환은 {summary['strict_surface_switches']}쌍"
            f"({switch_ids})이다. 그중 backgrounded가 reasoning으로 회복되는 쌍은 "
            f"{summary['strict_reasoning_switches']}개뿐이다.",
        ),
        callout(
            f"reasoning 회복 후보도 자연 종료는 {quality['thinking_completed']}/"
            f"{quality['thinking_completion_observed_n']}, 토큰 상한 도달은 "
            f"{quality['thinking_hit_max']}/{quality['thinking_hit_max_observed_n']}이다. "
            "따라서 잘린 reasoning과 자연 완료를 계속 분리해 보고한다.",
            "⚠️",
        ),
        block("heading_3", "다음 데이터 iteration"),
        block(
            "numbered_list_item",
            "문항 수가 아니라 실제 전환쌍을 목표로 한다. 우선 엄격 전환쌍 10개를 만든다.",
        ),
        block(
            "numbered_list_item",
            "후보 생성 전에 최소 수정쌍과 확인용 paraphrase를 함께 만들고, 확인용 표현은 "
            "선별 과정에서 열지 않는다.",
        ),
        block(
            "numbered_list_item",
            "10쌍 확보 후 전체 residual의 층×토큰 위치를 먼저 patch한다. 이 게이트가 "
            "통과한 뒤에만 단일 SAE feature와 작은 feature 묶음을 비교한다.",
        ),
        table(
            ["게이트", "현재", "목표", "판정"],
            [
                [
                    "원인 위치 탐색",
                    str(causal["observed_strict_switches"]),
                    str(causal["target_strict_switches"]),
                    "보류" if not causal["ready"] else "통과",
                ],
                [
                    "SAE 양성 seed",
                    str(sae["observed_rescue_seeds"]),
                    str(sae["target_rescue_seeds"]),
                    "보류" if not sae["ready"] else "통과",
                ],
                [
                    "SAE clean seed",
                    str(sae["observed_clean_seeds"]),
                    str(sae["target_clean_seeds"]),
                    "보류" if not sae["ready"] else "통과",
                ],
            ],
        ),
        code_block(
            f"report: {report_path.relative_to(ROOT).as_posix()}\n"
            "command: uv run python scripts/screen_reasoning_cohorts.py\n"
            f"result marker: {COHORT_RESULT_MARKER}"
        ),
    ]


def append_children(page_id: str, blocks: list[dict[str, Any]]) -> None:
    remaining = list(blocks)
    while remaining:
        chunk, remaining = remaining[:100], remaining[100:]
        request("PATCH", f"{NOTION_API}/blocks/{page_id}/children", {"children": chunk})


def block_plain_text(item: dict[str, Any]) -> str:
    kind = item.get("type")
    payload = item.get(kind, {}) if kind else {}
    pieces = payload.get("rich_text", [])
    return "".join(
        piece.get("plain_text") or piece.get("text", {}).get("content", "") for piece in pieces
    )


def page_has_marker(page_id: str, marker: str) -> bool:
    cursor: str | None = None
    while True:
        query: dict[str, Any] = {"page_size": 100}
        if cursor:
            query["start_cursor"] = cursor
        response = request(
            "GET",
            f"{NOTION_API}/blocks/{page_id}/children?{urlencode(query)}",
        )
        if any(marker in block_plain_text(row) for row in response.get("results", [])):
            return True
        if not response.get("has_more"):
            return False
        cursor = response.get("next_cursor")
        if not cursor:
            raise RuntimeError("Notion returned has_more without next_cursor")


def page_has_final_result(page_id: str) -> bool:
    return page_has_marker(page_id, FINAL_RESULT_MARKER)


def preview_blocks(blocks: list[dict[str, Any]]) -> None:
    print(f"title: {TITLE}")
    print(f"blocks: {len(blocks)}")
    for item in blocks:
        kind = item["type"]
        if kind == "table":
            width = item["table"]["table_width"]
            height = len(item["table"]["children"])
            print(f"  [table {width}x{height}]")
            continue
        text = block_plain_text(item)
        print(f"  [{kind}] {text[:160]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--page-id")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--append-final-results",
        action="store_true",
        help="append the consolidated 64-case and 4,096-token smoke result",
    )
    parser.add_argument(
        "--append-cohort-screening",
        action="store_true",
        help="append the outcome-gated cohort audit and next data iteration",
    )
    parser.add_argument("--full-report", type=Path, default=FINAL_FULL_REPORT)
    parser.add_argument("--smoke-report", type=Path, default=FINAL_SMOKE_REPORT)
    parser.add_argument("--cohort-report", type=Path, default=COHORT_REPORT)
    parser.add_argument(
        "--force-append",
        action="store_true",
        help="append even if the final-result marker already exists",
    )
    args = parser.parse_args()

    if args.append_final_results and args.append_cohort_screening:
        parser.error("choose only one append mode")
    append_mode = args.append_final_results or args.append_cohort_screening
    if append_mode:
        if args.run_dir:
            parser.error("--run-dir cannot be used with an append mode")
        if not args.page_id and not args.dry_run:
            parser.error("--page-id is required when appending results")
    elif bool(args.page_id) != bool(args.run_dir):
        parser.error("--page-id and --run-dir must be supplied together")
    if args.force_append and not append_mode:
        parser.error("--force-append requires an append mode")

    if args.append_final_results:
        blocks = final_result_blocks(args.full_report.resolve(), args.smoke_report.resolve())
    elif args.append_cohort_screening:
        blocks = cohort_screening_blocks(args.cohort_report.resolve())
    else:
        blocks = result_blocks(args.run_dir.resolve()) if args.run_dir else initial_blocks()
    if args.dry_run:
        preview_blocks(blocks)
        return

    if append_mode:
        marker = FINAL_RESULT_MARKER if args.append_final_results else COHORT_RESULT_MARKER
        if not args.force_append and page_has_marker(args.page_id, marker):
            print(f"skipped_duplicate: {args.page_id} ({marker})")
            return
        append_children(args.page_id, blocks)
        print(f"results_appended: {args.page_id} ({marker})")
        return

    if args.page_id:
        append_children(args.page_id, blocks)
        print(f"updated: {args.page_id}")
        return

    page = request(
        "POST",
        f"{NOTION_API}/pages",
        {
            "parent": {"page_id": PARENT_PAGE_ID},
            "properties": {"title": {"title": rich(TITLE)}},
            "children": blocks[:100],
        },
    )
    append_children(page["id"], blocks[100:])
    print(f"published_id: {page['id']}")
    print(f"published_url: {page.get('url')}")


if __name__ == "__main__":
    main()

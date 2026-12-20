"""Publish two 2026-09-06 pages: a progress/next-steps note for the canonical-trap
free-generation work, and a very short project recap (background/goal/status).

Usage:
    uv run python scripts/publish_notion_2026_09_06.py --dry-run
    uv run python scripts/publish_notion_2026_09_06.py
"""

from __future__ import annotations

import argparse
from typing import Any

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

PROGRESS_TITLE = "2026-09-06 · Canonical-trap free-generation 점검과 다음 단계"
RECAP_TITLE = "2026-09-06 · 연구 리캡 — 배경·목적·지금까지"


def progress_blocks() -> list[dict[str, Any]]:
    return [
        callout(
            "canonical_traps_v1에서 5개 family(months/brick/apples/subtract/monty) × "
            "3 condition(original/backgrounded/focused) 표본으로, Qwen3.5 4개 스케일의 "
            "실제 free-text 출력(thinking off/on)을 직접 비교 가능한 자료로 만들었다. "
            "2B/9B/27B는 19/19 확보, 35B-A3B는 15/19.",
            "🧭",
        ),
        block("heading_2", "테스트한 것"),
        block(
            "paragraph",
            "목적: input(문제) | think-off 출력 | think-on 출력을 모델별로 나란히 놓고 "
            "직접 읽을 수 있는 산출물을 만든다. 27B는 이미 진행 중이던 "
            "00_canon_reasoning_gap_27b(64케이스 전체, binary_choice)의 raw response에서 "
            "5-family 표본만 추출해 재사용했고, 2B/9B/35B-A3B는 같은 표본으로 새로 "
            "free-generation job(max_new_tokens=4096)을 돌렸다.",
        ),
        table(
            ["모델", "확보", "비고"],
            [
                ["Qwen3.5-2B", "19/19", "G4, 정상 완료"],
                ["Qwen3.5-9B", "19/19", "G4, 재시도 1회 후 완료"],
                ["Qwen3.5-27B", "19/19", "기존 reasoning-gap 실행분(64케이스)에서 추출"],
                [
                    "Qwen3.5-35B-A3B",
                    "15/19",
                    "3회 재시도 모두 최종 다운로드 실패 — 진행 중 체크포인트로 30/38 복구",
                ],
            ],
        ),
        block("heading_3", "겪은 인프라 이슈 3종 (코드 문제 아님)"),
        block(
            "numbered_list_item",
            "동시 G4 세션 충돌 — 자동 감지로 새 세션을 띄우는 순간, 다른 세션이 거의 "
            "동시에 G4 재개 세션을 띄워 실제 충돌 발생. 낮은 우선순위 쪽을 즉시 중단해 "
            "회피(손실 3건).",
        ),
        block(
            "numbered_list_item",
            "G4 런타임 수명 — 동시성과 무관하게, 단일 세션도 ~1시간 넘게 돌면 원격 "
            "런타임이 사라짐. 다른 세션이 이미 겪고 shard로 재개해 해결한 사례를 참고.",
        ),
        block(
            "numbered_list_item",
            "다운로드 좀비 패턴 — 원격 스크립트가 정상 종료(zip 생성 로그까지 출력)한 "
            "직후, 세션은 IDLE인데 `/content` 자체가 사라져 최종 다운로드가 100% 실패. "
            "35B-A3B에서 독립 세션으로 3연속 재현 — 모델 특이적일 가능성. `--keep` + "
            "실행 중 병렬 폴링(원본 responses.json을 15초 간격으로 선점 다운로드)으로 "
            "부분 복구.",
        ),
        block("heading_3", "만든 산출물"),
        block("bulleted_list_item", "Colab Job Console — 오늘 세션들의 간트 타임라인 대시보드(스냅샷)"),
        block(
            "bulleted_list_item",
            "Trap Transcripts — 19케이스 × 4모델 × off/on 실제 답변과 reasoning 전문을 "
            "펼쳐볼 수 있는 뷰어",
        ),
        block("heading_3", "부수적으로 조사한 것 — reasoning 토큰 과다 출력 제어"),
        block(
            "paragraph",
            "지금 파이프라인은 이미 일종의 budget forcing(예산 도달 시 강제 `</think>` + "
            "정답 강제)을 쓰고 있음을 재확인. 추가로 찾은 저비용 레시피: "
            "Chain-of-Draft 프롬프트(단계당 5단어 제한, 토큰 최대 92% 절감 보고), "
            "추론 중 개입형 Budget Guidance(보조 예측 모델 + logits processor, "
            "재학습 불필요, HF generate()에 훅 가능). 재학습이 필요한 RL length-penalty "
            "계열(ThinkPrune, LAPO 등)은 지금 단계에서는 보류.",
        ),
        block("heading_2", "앞으로 할 것"),
        block(
            "numbered_list_item",
            "35B-A3B 나머지 4케이스(subtract_until__focused, monty_forgot 전체)를 "
            "재시도할지, 15/19로 확정하고 넘어갈지 결정.",
        ),
        block(
            "numbered_list_item",
            "reasoning 길이 제어: 가장 싼 옵션(Chain-of-Draft 스타일 시스템 프롬프트)을 "
            "canon_freegen 표본 같은 소규모 세트로 A/B 테스트 — 정답률·함정률을 유지하며 "
            "토큰이 줄어드는지 확인.",
        ),
        block(
            "numbered_list_item",
            "다운로드 좀비 패턴은 원인 미확정 — 필요하면 병렬 폴링 방식을 임시 스크립트가 "
            "아니라 launch_colab.py 표준 유틸로 승격할지 검토.",
        ),
        block(
            "numbered_list_item",
            "본 연구 로드맵(2026-08-30 페이지에 기록된 순서)은 그대로 유지: 문항을 "
            "역할별(양성/어려운 통제/보존 통제)로 나눈 뒤, 층·토큰 위치 causal "
            "localization → 단일 feature 대신 저차원 방향/feature 묶음 재탐색 → 관련 "
            "과제 전이 검증.",
        ),
    ]


def recap_blocks() -> list[dict[str, Any]]:
    return [
        block("heading_2", "배경"),
        block(
            "paragraph",
            "2026년 프론티어 모델은 사람의 휴리스틱 약점(어림산, 순서 편향 등)을 겨냥한 "
            "함정을 대부분 무추론 모드에서도 맞힌다. 그런데 여전히 통하는 함정이 하나 "
            "있다: 유명한 퍼즐의 전제를 살짝 바꿔서 정답이 달라지게 만들면, 즉답 모드는 "
            "'가중치에 새겨진' 원래 유명 정답을 그대로 뱉는다. 생각(reasoning)을 시키면 "
            "스스로 알아채고 고친다.",
        ),
        block("heading_2", "목적"),
        block(
            "paragraph",
            "이 함정이 내부적으로 어떻게 일어나는지 찾아서, 최종적으로는 '생각 과정을 "
            "출력하지 않고도' 모델이 함정을 피하게 만들 수 있는지 확인하는 것. 목표 "
            "스토리는 네 단계다:",
        ),
        block("numbered_list_item", "생각 없이 즉답하면 함정에 빠진다."),
        block("numbered_list_item", "생각을 시키면 함정에서 벗어나 정답으로 돌아온다."),
        block(
            "numbered_list_item",
            "함정을 지지하는 내부 표상(SAE feature 또는 방향)을 찾아 억제하면, 생각 "
            "없이도 정답을 낸다.",
        ),
        block(
            "numbered_list_item",
            "같은 개입이 비슷한 함정 문제에도 통하고, 관계없는 성능은 망가뜨리지 않는다.",
        ),
        block("heading_2", "지금까지 한 것"),
        block(
            "paragraph",
            "1·2번(행동 현상)은 여러 데이터셋·여러 모델 스케일에서 반복 확인됐다. 가장 "
            "최근 세트인 canonical_traps_v1(암기 정답 함정)에서는 27B가 생각을 끄면 "
            "함정에 빠지고(수정 문항 함정률 50%), 생각을 켜면 정답률이 뚜렷하게 오른다"
            "(+32.6%p, 함정→정답 전환 15건 / 반대 전환 0건).",
        ),
        block(
            "paragraph",
            "3번(내부 원인 찾기)은 지금까지 전부 실패했다. 단일 SAE feature 후보들, "
            "저차원 방향(difference-in-means) 모두 held-out에서 재현되지 않았다 — "
            "선택 편향이거나, 효과 크기가 측정 해상도보다 작았다. 아직 이 함정을 "
            "매개하는 내부 기제를 찾지 못했다는 것이 정직한 현재 결론이다.",
        ),
        block("paragraph", "4번(전이 검증)은 3번이 안 됐으므로 아직 시도할 단계가 아니다."),
        callout(
            "현재 위치: 행동 현상은 확보, 내부 메커니즘은 미확보. 다음 단계는 층·토큰 "
            "위치를 바꿔가며 답이 실제로 뒤집히는 지점을 먼저 찾는 causal localization "
            "이다 — feature 검색은 그 다음이다.",
            "📍",
        ),
    ]


def preview(title: str, blocks: list[dict[str, Any]]) -> None:
    print(f"title: {title}")
    print(f"blocks: {len(blocks)}")
    for item in blocks:
        kind = item["type"]
        if kind == "table":
            width = item["table"]["table_width"]
            height = len(item["table"]["children"])
            print(f"  [table {width}x{height}]")
            continue
        payload = item.get(kind, {})
        text = "".join(p["text"]["content"] for p in payload.get("rich_text", []))
        print(f"  [{kind}] {text[:140]}")


def publish(title: str, blocks: list[dict[str, Any]]) -> None:
    page = request(
        "POST",
        f"{NOTION_API}/pages",
        {
            "parent": {"page_id": PARENT_PAGE_ID},
            "properties": {"title": {"title": rich(title)}},
            "children": blocks[:100],
        },
    )
    page_id = page["id"]
    rest = blocks[100:]
    while rest:
        chunk, rest = rest[:100], rest[100:]
        request("PATCH", f"{NOTION_API}/blocks/{page_id}/children", {"children": chunk})
    print(f"published: {title}")
    print(f"  id : {page_id}")
    print(f"  url: {page.get('url')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pages = [
        (PROGRESS_TITLE, progress_blocks()),
        (RECAP_TITLE, recap_blocks()),
    ]

    if args.dry_run:
        for title, blocks in pages:
            preview(title, blocks)
            print()
        return

    for title, blocks in pages:
        publish(title, blocks)


if __name__ == "__main__":
    main()

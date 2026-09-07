"""Publish the 2026-09-07 CRT authoring result and next decision to Notion."""

from __future__ import annotations

import argparse
from typing import Any

from publish_notion_2026_08_23 import (
    NOTION_API,
    PARENT_PAGE_ID,
    block,
    callout,
    request,
    rich,
    table,
)

TITLE = "2026-09-07 · CRT 데이터 확장 2회 결과와 다음 결정"


def page_blocks() -> list[dict[str, Any]]:
    return [
        callout(
            "결론: 유명 정답 기억은 17개 중 16개에서 살아 있었지만, trap과 clean이 함께 "
            "통과한 새 family는 두 번의 작성 실험 모두 0개였다. 새 후보는 SAE 데이터로 "
            "승격하지 않고, 기존 행동 양성군에서 층·토큰 위치를 먼저 찾는다.",
            "🧭",
        ),
        block("heading_2", "오늘 확인한 것"),
        table(
            ["단계", "규모", "결과"],
            [
                ["원형 정답 기억", "17 family", "16 key alive / 1 weak"],
                ["넓은 1차 작성", "11 family · 22 case", "paired gate 0/11"],
                ["가까운 후보 미세 탐색", "4 family × 3표현 · 24 case", "0/12 pair · 0/4 family"],
            ],
        ),
        block(
            "paragraph",
            "판정은 실제 무추론 제한생성과 같은 채팅 형식의 첫 선택 지점으로 통일했다. "
            "trap은 함정답 우세 +0.5 이상, clean은 정답 우세 -0.5 이하, 입력 길이 차이는 "
            "4토큰 이하이면서 비율 0.9–1.1이어야 했다.",
        ),
        block("heading_3", "왜 0개인가"),
        block(
            "bulleted_list_item",
            "1차 11개에서는 모델이 수정 조건을 무추론에서도 바로 반영해 모든 trap에서 "
            "정답을 선호했다.",
        ),
        block(
            "bulleted_list_item",
            "2차에서 nickel-labeled-other와 lockers-99-students는 trap에서 함정답을 골랐지만, "
            "clean에서도 그대로 틀렸다. 이는 직관 억제 대조가 아니라 문장 이해 실패에 가깝다.",
        ),
        block(
            "paragraph",
            "따라서 '유명 답을 잘 기억하는 문제를 많이 모으면 SAE feature가 나온다'는 가설은 "
            "불충분하다. 기억은 필요조건이지만, 배경화된 작은 수정만 선택적으로 놓치고 같은 "
            "내용을 전경화하면 풀리는 clean contrast가 더 중요한 조건이다.",
        ),
        block("heading_2", "다음 진행 순서"),
        block(
            "numbered_list_item",
            "오늘 실패 세트는 음성 결과로 동결하고 confirmation은 실행하지 않는다.",
        ),
        block(
            "numbered_list_item",
            "기존 canonical_traps_v1에서 thinking OFF=함정답, ON=정답인 사례를 family 단위로 "
            "다시 묶는다.",
        ),
        block(
            "numbered_list_item",
            "trap과 resolved/focused 표현 사이 activation을 층 × 토큰 위치별로 바꿔 끼워, "
            "실제 답이 뒤집히는 causal 위치를 먼저 찾는다.",
        ),
        block(
            "numbered_list_item",
            "찾은 위치에서 단일 SAE latent뿐 아니라 작은 latent 묶음·저차원 방향·출력 방향 "
            "정렬을 함께 비교한다.",
        ),
        block(
            "numbered_list_item",
            "family holdout과 봉인 clean twin으로 재현한 뒤에만 무추론 steering과 다른 benchmark "
            "전이를 평가한다.",
        ),
        callout(
            "SAE 본실험 최소선은 독립 family 3개, 권장선은 8–10개다. 하지만 causal "
            "localization은 현재의 행동 양성군으로 바로 시작할 수 있다.",
            "📍",
        ),
    ]


def preview() -> None:
    blocks = page_blocks()
    print(f"title: {TITLE}")
    print(f"blocks: {len(blocks)}")


def publish() -> None:
    page = request(
        "POST",
        f"{NOTION_API}/pages",
        {
            "parent": {"page_id": PARENT_PAGE_ID},
            "properties": {"title": {"title": rich(TITLE)}},
            "children": page_blocks(),
        },
    )
    print(f"published: {TITLE}")
    print(f"url: {page.get('url')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        preview()
    else:
        publish()


if __name__ == "__main__":
    main()

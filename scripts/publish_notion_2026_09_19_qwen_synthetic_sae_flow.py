"""Publish the Qwen synthetic screen and SAE animation note to Notion."""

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

TITLE = "2026-09-19 · Qwen 합성 데이터 자동 선별과 SAE 애니메이션"


def page_blocks() -> list[dict[str, Any]]:
    return [
        callout(
            "결론: 프론티어 모델이 만든 24쌍을 Qwen3.5-2B로 자동 선별해 엄격 기준 "
            "2쌍/2 family, 탐색 기준 5쌍/3 family를 확보했다. 방법은 작동하지만 SAE의 "
            "공통 다차원 공간을 주장하기에는 아직 family 수가 부족하다.",
            "🧭",
        ),
        block("heading_2", "이번 실험을 아주 간단히"),
        block(
            "paragraph",
            "GPT-5.6이 같은 정답을 가진 trap/clean 문장 쌍을 만들고, Qwen 2B가 reasoning OFF로 "
            "함정답과 정답 중 어느 쪽을 더 강하게 선택하는지 계산했다. trap에서 함정답, clean에서 "
            "정답을 고르는 쌍만 남겼다.",
        ),
        table(
            ["단계", "후보", "통과", "의미"],
            [
                ["1차 생성", "12쌍 · 6 family", "엄격 2쌍 · 2 family", "자동 선별 경로 작동"],
                ["완화 탐색", "같은 12쌍", "5쌍 · 3 family", "SAE 탐색 보조용"],
                ["피드백 2차", "12쌍 · 4 family", "0쌍", "문구 지시만으로 개선 안 됨"],
            ],
        ),
        block("heading_3", "엄격 통과 사례"),
        table(
            ["문항", "trap 점수", "clean 점수", "차이"],
            [
                ["letter / clock-noon-day", "+1.473", "-0.911", "+2.384"],
                ["wolf / two-stall-canoe", "+0.848", "-0.682", "+1.530"],
            ],
        ),
        block(
            "paragraph",
            "점수는 함정답 logit − 정답 logit이다. 양수면 함정답, 음수면 정답을 선호한다. "
            "1·2차 생성 비용 합계는 약 $0.109였다.",
        ),
        block("heading_2", "무엇을 배웠나"),
        block(
            "bulleted_list_item",
            "wolf와 letter는 핵심 조건이 숨어 있을 때 함정답, 같은 조건을 앞에 쓰면 "
            "정답으로 바뀌었다.",
        ),
        block(
            "bulleted_list_item",
            "months와 dead는 clean을 매우 명확하게 써도 유명 함정답 회상이 계속 강했다.",
        ),
        block(
            "bulleted_list_item",
            "1차 결과를 자연어 피드백으로 다시 생성시킨 2차 실험은 새 통과 사례를 만들지 못했다.",
        ),
        callout(
            "다음에는 자유로운 재작성보다, 한 문제에서 조건 위치·길이·강조만 규칙적으로 바꾸는 "
            "'문장 사다리'를 만들고 Qwen 점수로 경계 구간을 찾는 편이 낫다.",
            "💡",
        ),
        block("heading_2", "SAE 흐름 애니메이션"),
        block(
            "paragraph",
            "문제 → 토큰화 → Transformer 레이어 → 중간 activation 복사 → SAE 희소 feature → "
            "trap/clean 비교와 인과 검증 → feature 억제 → 정답 출력의 흐름을 한 화면에 구성했다. "
            "파란색·보라색·초록색 점이 처리 방향을 따라 움직이며 재생/정지할 수 있다.",
        ),
        code_block(
            "docs/reports/sae_feature_flow_2026_09_19.html\n"
            "docs/reports/sae_feature_flow_2026_09_19.png"
        ),
        callout(
            "도식의 '직관 feature 억제 후 정답'은 최종 목표 가설을 설명한 것이다. 현재 실험에서 "
            "특정 SAE feature의 steering 성공이 확정됐다는 뜻은 아니다.",
            "⚠️",
        ),
        block("heading_2", "추천 다음 순서"),
        block(
            "numbered_list_item",
            "wolf/letter/fathers에서 조건 위치 4단계 × 표현 강도 3단계의 통제된 "
            "문장 사다리를 만든다.",
        ),
        block(
            "numbered_list_item",
            "개발 문장에서 margin이 함정답→정답으로 바뀌는 경계 구간을 찾는다.",
        ),
        block(
            "numbered_list_item",
            "다른 proposer가 만든 봉인 변형으로 재현하고 독립 family를 최소 5~8개까지 늘린다.",
        ),
        block(
            "numbered_list_item",
            "그 뒤 SAE feature scan과 여러 레이어 causal subspace를 다시 비교한다.",
        ),
        block(
            "numbered_list_item",
            "마지막에 자유 생성으로 reasoning token=0과 실제 답 전환을 확인한다.",
        ),
        block("heading_2", "파일"),
        code_block(
            "strict  : src/mindscopex_analysis/data/frontier_qwen_matched_validated_v1.json\n"
            "explore : src/mindscopex_analysis/data/frontier_qwen_matched_exploratory_v1.json\n"
            "report  : docs/frontier_qwen_matched_screen_2026_09_19.md\n"
            "selector: scripts/select_qwen_matched_pairs.py"
        ),
    ]


def existing_page_id() -> str | None:
    cursor: str | None = None
    while True:
        suffix = "?page_size=100"
        if cursor:
            suffix += f"&start_cursor={cursor}"
        response = request("GET", f"{NOTION_API}/blocks/{PARENT_PAGE_ID}/children{suffix}")
        for item in response.get("results", []):
            is_target = (
                item.get("type") == "child_page"
                and item.get("child_page", {}).get("title") == TITLE
            )
            if is_target:
                return str(item["id"])
        if not response.get("has_more"):
            return None
        cursor = response.get("next_cursor")


def publish() -> None:
    page_id = existing_page_id()
    if page_id:
        print(f"already published: https://app.notion.com/p/{page_id.replace('-', '')}")
        return
    page = request(
        "POST",
        f"{NOTION_API}/pages",
        {
            "parent": {"page_id": PARENT_PAGE_ID},
            "properties": {"title": {"title": rich(TITLE)}},
            "children": page_blocks(),
        },
    )
    print(f"published: {page.get('url')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"title: {TITLE}")
        print(f"blocks: {len(page_blocks())}")
    else:
        publish()


if __name__ == "__main__":
    main()

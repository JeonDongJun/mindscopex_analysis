"""Append the 2026-09-07 causal-localization follow-up to today's Notion page."""

from __future__ import annotations

import argparse
from typing import Any

from publish_notion_2026_08_23 import NOTION_API, block, callout, request, table

PAGE_ID = "3d30df78-43fe-8188-89d4-dcacb56c4f07"
SECTION_TITLE = "후속 업데이트 · causal localization과 토큰 편향 대조"


def page_blocks() -> list[dict[str, Any]]:
    return [
        {"object": "block", "type": "divider", "divider": {}},
        block("heading_2", SECTION_TITLE),
        callout(
            "결론: dead-cat의 답 선택 정보가 강해지는 층은 47–50층 부근으로 좁혔다. "
            "하지만 calibration clean−trap 방향은 평범한 0-vs-50 문제 10/10에서도 "
            "숫자 0을 밀었다. 현재 방향은 직관 억제가 아니라 답 토큰 편향으로 보고 폐기한다.",
            "🔬",
        ),
        block("heading_3", "1. 층별 전체 상태 교환"),
        table(
            ["확인", "calibration", "confirmation wording"],
            [
                ["원래 trap margin", "+1.960 (함정답)", "+1.960 (동일 trap 문장)"],
                ["원래 clean margin", "−4.644 (정답)", "−1.078 (정답)"],
                ["첫 단방향 flip", "L47", "L47"],
                ["첫 양방향 flip", "L50", "L49"],
                ["공통 양방향 구간", "L50–56", "L50–56"],
            ],
        ),
        block(
            "paragraph",
            "초기 L7–31은 최대 변화가 0.044 nat 이하였고, L39 이후 커져 L47–50에서 "
            "실제 답 선택을 넘었다. 이는 마지막 입력 토큰의 전체 residual에 답 상태가 언제 "
            "충분해지는지 보여줄 뿐, SAE feature나 reasoning 시작 층을 뜻하지 않는다.",
        ),
        block("heading_3", "2. 한 방향 steering 파일럿"),
        block(
            "paragraph",
            "calibration L50에서 d=clean−trap을 만들었다. 동일 trap에 +d를 넣으면 "
            "+1.960→−1.636, 다른 clean wording에 −d를 넣으면 −1.078→+0.686으로 "
            "양방향 flip했다. 다만 alpha=1 개입 크기가 residual norm의 약 48%이고, "
            "evaluation trap은 source trap과 완전히 같은 문장이므로 탐색적 구현 확인이다.",
        ),
        block("heading_3", "3. 0-vs-50 편향 대조"),
        table(
            ["항목", "결과"],
            [
                ["중립 문제", "정답 0 다섯 개 + 정답 50 다섯 개"],
                ["baseline", "10/10 정답"],
                ["+d가 0을 미는 비율", "10/10"],
                ["logit(0)−logit(50) 평균 변화", "+3.335 nat"],
                ["변화 범위", "+1.261 ~ +6.163 nat"],
                ["dead-cat 정답 방향 변화", "+3.597 nat (중립 범위 안)"],
            ],
        ),
        callout(
            "일반 문제는 원래 margin이 커서 정확도 10/10을 유지했지만, 50이 정답인 다섯 "
            "문제도 모두 0 쪽으로 3.70–6.16 nat 밀렸다. 따라서 dead-cat 개선을 별도 "
            "직관 억제 효과로 해석할 수 없다.",
            "⛔",
        ),
        block("heading_3", "다음 순서"),
        block(
            "numbered_list_item",
            "마지막 assistant 토큰의 단일 방향은 중단하고 음성 결과로 보존한다.",
        ),
        block(
            "numbered_list_item",
            "died·morning 같은 조건 단어 위치를 같은 토큰끼리 패치해 의미 정보 전달을 본다.",
        ),
        block(
            "numbered_list_item",
            "L43·L47에서 attention 출력과 MLP 출력을 나눠 어느 부분이 효과를 전달하는지 본다.",
        ),
        block(
            "numbered_list_item",
            "답 숫자가 다른 최소 3개, 권장 8–10개 독립 family에서 leave-one-family-out "
            "공통 방향이 재현될 때만 SAE latent 비교로 넘어간다.",
        ),
        block(
            "numbered_list_item",
            "설정을 고정한 뒤 실제 thinking-OFF 생성에서 정답과 reasoning token=0을 확인하고, "
            "그 후에 일반 능력·다른 benchmark 전이를 평가한다.",
        ),
    ]


def _plain_text(item: dict[str, Any]) -> str:
    kind = item.get("type")
    payload = item.get(kind, {}) if isinstance(kind, str) else {}
    rich_text = payload.get("rich_text", []) if isinstance(payload, dict) else []
    return "".join(
        str(part.get("plain_text") or part.get("text", {}).get("content") or "")
        for part in rich_text
        if isinstance(part, dict)
    )


def already_appended() -> bool:
    response = request(
        "GET",
        f"{NOTION_API}/blocks/{PAGE_ID}/children?page_size=100",
    )
    return any(_plain_text(item) == SECTION_TITLE for item in response.get("results", []))


def publish() -> None:
    if already_appended():
        print(f"already appended: {SECTION_TITLE}")
        return
    request(
        "PATCH",
        f"{NOTION_API}/blocks/{PAGE_ID}/children",
        {"children": page_blocks()},
    )
    print(f"appended: {SECTION_TITLE}")
    print("url: https://app.notion.com/p/3d30df7843fe818889d4dcacb56c4f07")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"section: {SECTION_TITLE}")
        print(f"blocks: {len(page_blocks())}")
    else:
        publish()


if __name__ == "__main__":
    main()

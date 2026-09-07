"""Append the changed-condition explanation and commit hash to today's Notion page."""

from __future__ import annotations

import argparse
import subprocess
from typing import Any

from publish_notion_2026_08_23 import NOTION_API, block, callout, request, table

PAGE_ID = "3d30df78-43fe-8188-89d4-dcacb56c4f07"
SECTION_TITLE = "다음 테스트 · 바뀐 조건으로 무엇을 구분하나"


def commit_hash() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        text=True,
    ).strip()


def page_blocks(revision: str) -> list[dict[str, Any]]:
    return [
        {"object": "block", "type": "divider", "divider": {}},
        block("heading_2", SECTION_TITLE),
        callout(
            "한 줄 설명: 예전에는 답을 내기 직전의 '답 버튼'을 건드렸고, 이제는 문제 속 "
            "핵심 조건을 읽는 내부 상태를 건드려도 답이 달라지는지 확인한다.",
            "🧪",
        ),
        table(
            ["조건", "무엇을 테스트하나", "의미 신호라면", "답 편향이라면"],
            [
                [
                    "died / morning 토큰",
                    "이미 죽었다는 조건 처리",
                    "이 위치만 바꿔도 답 이동",
                    "효과 없음",
                ],
                [
                    "L43·L47 attention",
                    "조건을 뒤쪽으로 읽어오기",
                    "attention 효과 재현",
                    "마지막 답 위치에서만 효과",
                ],
                [
                    "L43·L47 MLP",
                    "조건을 판단 특징으로 변환",
                    "MLP 효과 재현",
                    "특정 답 토큰만 상승",
                ],
                [
                    "답이 다른 family holdout",
                    "공통 기제가 문제 간 전이되는지",
                    "정답 표면과 무관하게 개선",
                    "0·특정 숫자에서만 변화",
                ],
            ],
        ),
        block("heading_3", "다음 실험의 판정 방식"),
        block(
            "bulleted_list_item",
            "clean의 died 상태를 trap에 넣어 함정답→정답이 되고, 반대 방향도 움직이는지 본다.",
        ),
        block(
            "bulleted_list_item",
            "died가 morning·probability·무관 토큰보다 선택적으로 강한지 비교한다.",
        ),
        block(
            "bulleted_list_item",
            "attention과 MLP를 따로 바꿔 조건 읽기와 판단 변환 중 어디에서 효과가 생기는지 본다.",
        ),
        block(
            "bulleted_list_item",
            "답값이 다른 최소 3개 family에서 leave-one-family-out으로 같은 방향인지 확인한다.",
        ),
        block(
            "bulleted_list_item",
            "중립 문제와 clean 정확도가 유지돼야 하고, 마지막에는 실제 thinking-OFF 생성에서 "
            "정답 및 reasoning token=0을 확인한다.",
        ),
        callout(
            "승격 기준: 의미 위치에서 인과 효과가 있고, 특정 답 표면을 일괄적으로 미는 현상이 "
            "없으며, 서로 다른 답을 가진 held-out family에서도 재현될 것. 그 전에는 SAE latent나 "
            "타 benchmark 향상을 주장하지 않는다.",
            "✅",
        ),
        block("paragraph", f"관련 구현 revision: {revision}"),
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
    revision = commit_hash()
    request(
        "PATCH",
        f"{NOTION_API}/blocks/{PAGE_ID}/children",
        {"children": page_blocks(revision)},
    )
    print(f"appended: {SECTION_TITLE}")
    print(f"revision: {revision}")
    print("url: https://app.notion.com/p/3d30df7843fe818889d4dcacb56c4f07")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"section: {SECTION_TITLE}")
        print(f"blocks: {len(page_blocks(commit_hash()))}")
    else:
        publish()


if __name__ == "__main__":
    main()

"""Publish a concise, reviewed CRT research recap under the project Notion page.

Usage:
    python3 scripts/publish_notion_qwen_week_2026_10_02.py --markdown PATH --dry-run
    python3 scripts/publish_notion_qwen_week_2026_10_02.py --markdown PATH --publish
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from publish_notion_2026_08_23 import NOTION_API, PARENT_PAGE_ID, block, request, rich

TITLE = "2026-09-14~10-03 · CRT·J-Lens 연구 핵심 요약"


def markdown_blocks(markdown: str) -> list[dict]:
    """Translate the deliberately small recap format into editable Notion blocks."""

    body = markdown.split("<!-- HUMANIZE-SUMMARY -->", 1)[0]
    blocks: list[dict] = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            blocks.append(block("heading_2", line[3:]))
        elif line.startswith("### "):
            blocks.append(block("heading_3", line[4:]))
        elif line.startswith("- "):
            blocks.append(block("bulleted_list_item", line[2:]))
        elif re.match(r"^\d+\.\s", line):
            blocks.append(block("numbered_list_item", re.sub(r"^\d+\.\s", "", line)))
        else:
            blocks.append(block("paragraph", line))
    if not blocks:
        raise ValueError("no publishable blocks found")
    if len(blocks) > 100:
        raise ValueError("Notion page would exceed the 100-child create limit")
    return blocks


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()

    blocks = markdown_blocks(args.markdown.read_text(encoding="utf-8"))
    if args.dry_run:
        print(f"DRY_RUN title={TITLE!r} blocks={len(blocks)}")
        return

    page_id = existing_page_id()
    if page_id:
        print(f"ALREADY_PUBLISHED https://app.notion.com/p/{page_id.replace('-', '')}")
        return
    page = request(
        "POST",
        f"{NOTION_API}/pages",
        {
            "parent": {"page_id": PARENT_PAGE_ID},
            "properties": {"title": {"title": rich(TITLE)}},
            "children": blocks,
        },
    )
    print(f"PUBLISHED {page.get('url')}")


if __name__ == "__main__":
    main()

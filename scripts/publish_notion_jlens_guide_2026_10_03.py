"""Publish the reviewed J-Lens/CRT explainer as a project Notion child page."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from publish_notion_2026_08_23 import NOTION_API, PARENT_PAGE_ID, request, rich

TITLE = "J-Lens로 무엇을 볼 수 있나 — CRT 연구 적용 (2026-10-03)"
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def rich_with_links(line: str) -> list[dict]:
    parts: list[dict] = []
    offset = 0
    for match in LINK.finditer(line):
        if match.start() > offset:
            parts.extend(rich(line[offset : match.start()]))
        parts.append(
            {
                "type": "text",
                "text": {"content": match.group(1), "link": {"url": match.group(2)}},
            }
        )
        offset = match.end()
    if offset < len(line):
        parts.extend(rich(line[offset:]))
    return parts or rich("")


def markdown_blocks(markdown: str) -> list[dict]:
    body = markdown.split("<!-- HUMANIZE-SUMMARY -->", 1)[0]
    blocks = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        if line.startswith("## "):
            kind, content = "heading_2", line[3:]
        elif line.startswith("- "):
            kind, content = "bulleted_list_item", line[2:]
        elif re.match(r"^\d+\.\s", line):
            kind, content = "numbered_list_item", re.sub(r"^\d+\.\s", "", line)
        else:
            kind, content = "paragraph", line
        blocks.append(
            {"object": "block", "type": kind, kind: {"rich_text": rich_with_links(content)}}
        )
    if not blocks or len(blocks) > 100:
        raise ValueError(f"invalid Notion block count: {len(blocks)}")
    return blocks


def existing_page_id() -> str | None:
    cursor = None
    while True:
        suffix = "?page_size=100"
        if cursor:
            suffix += f"&start_cursor={cursor}"
        response = request("GET", f"{NOTION_API}/blocks/{PARENT_PAGE_ID}/children{suffix}")
        for item in response.get("results", []):
            if item.get("type") == "child_page" and item.get("child_page", {}).get(
                "title"
            ) == TITLE:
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

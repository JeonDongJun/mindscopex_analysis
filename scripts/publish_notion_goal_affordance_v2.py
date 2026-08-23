"""Publish the Goal-Affordance v2 build and verification report to Notion.

Reads the artifacts rather than restating them by hand: the frozen dataset, the
referee summary, and -- once the Colab run lands -- the Qwen acceptance report.
Sections are marked so re-running updates nothing already posted.

Usage:
    uv run python scripts/publish_notion_goal_affordance_v2.py
    uv run python scripts/publish_notion_goal_affordance_v2.py --qwen-report <path>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
PAGE_ID = "3ad0df78-43fe-8154-9a5a-c6ea23c761c8"
NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2026-03-11"
MARKER = "[GA-V2-SCALE-2026-08-16]"
DATASET = ROOT / "src" / "mindscopex_analysis" / "data" / "goal_affordance_traps_v2.json"
POOL_DIR = ROOT / "results" / "goal_affordance_v2_scale"


def env_value(name: str) -> str:
    for raw in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip("'\"")
    raise RuntimeError(f"{name} is missing from .env")


def headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {env_value('NOTION_TOKEN')}",
        "Notion-Version": NOTION_VERSION,
        "Content-Type": "application/json",
    }


def request(method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, data=data, headers=headers(), method=method)
            with urllib.request.urlopen(req, timeout=60) as response:  # noqa: S310
                body = response.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 or 500 <= exc.code < 600:
                time.sleep(min(2**attempt, 10))
                continue
            raise RuntimeError(f"HTTP {exc.code}: {detail[:1200]}") from exc
    raise RuntimeError("Notion API retries exhausted")


def rich_text(text: str, *, bold: bool = False, code: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "type": "text",
            "text": {"content": text[:1990]},
            "annotations": {"bold": bold, "code": code},
        }
    ]


def block(kind: str, text: str) -> dict[str, Any]:
    return {"object": "block", "type": kind, kind: {"rich_text": rich_text(text)}}


def table(header: list[str], rows: list[list[str]]) -> dict[str, Any]:
    def row(cells: list[str]) -> dict[str, Any]:
        return {
            "object": "block",
            "type": "table_row",
            "table_row": {"cells": [rich_text(str(cell)) for cell in cells]},
        }

    return {
        "object": "block",
        "type": "table",
        "table": {
            "table_width": len(header),
            "has_column_header": True,
            "has_row_header": False,
            "children": [row(header)] + [row(cells) for cells in rows],
        },
    }


def page_contains_marker(marker: str) -> bool:
    cursor = None
    while True:
        url = f"{NOTION_API}/blocks/{PAGE_ID}/children?page_size=100"
        if cursor:
            url += f"&start_cursor={cursor}"
        payload = request("GET", url)
        for item in payload.get("results", []):
            value = item.get(item.get("type", ""), {})
            text = "".join(part.get("plain_text", "") for part in value.get("rich_text", []))
            if marker in text:
                return True
        if not payload.get("has_more"):
            return False
        cursor = payload.get("next_cursor")


def percent(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    return f"{float(value):.1%}"


def design_blocks(dataset: dict[str, Any], referee: dict[str, Any]) -> list[dict[str, Any]]:
    split = dataset["split"]["scenario_counts"]
    families = dataset["family_counts"]
    return [
        block("heading_2", "Goal-Affordance Traps v2 (scale) — 2026-08-16"),
        block(
            "paragraph",
            (
                f"{MARKER} v1은 27B에서 함정이 사라졌다(2B 65% → 9B 57% → 27B 48% "
                "lure-preferred). 원인은 결정적 사실이 세상 지식이라 스케일이 인출 "
                "정확도로 곧장 해결하기 때문이다. v2는 결정적 제약을 프롬프트 안에서 "
                "규정해 인출 문제를 결속(binding) 문제로 바꾼다."
            ),
        ),
        block("heading_3", "설계"),
        block(
            "bulleted_list_item",
            "규정된 제약: 결정적 규칙이 문항에서 처음 선언된다. 세상 지식으로 유추 불가.",
        ),
        block(
            "bulleted_list_item",
            "경쟁 개체: 유사한 대상 최소 둘. 목표는 하나에 묶이고 현저한 단서는 다른 쪽.",
        ),
        block(
            "bulleted_list_item",
            "참인 미끼 단서: 미끼는 거짓이 아니라 국소 최적. 질문 직전 마지막 절에 배치.",
        ),
        block(
            "bulleted_list_item",
            "측정 친화: 답 문자열 6단어 이하·문법 평행·첫 단어 상이 (teacher-forced margin 요건).",
        ),
        block("heading_3", "구성"),
        table(
            ["항목", "값"],
            [
                ["scenario", str(dataset["n_scenarios"])],
                ["case (4 condition)", str(dataset["n_cases"])],
                ["family", ", ".join(f"{k.split('_')[0]} {v // 4}" for k, v in families.items())],
                ["proposer", ", ".join(dataset.get("proposers", []))],
                [
                    "split",
                    f"calibration {split.get('calibration', 0)} / "
                    f"confirmation {split.get('confirmation', 0)}",
                ],
            ],
        ),
        block("heading_3", "검수 (frontier referee)"),
        block(
            "paragraph",
            (
                "referee는 함정 성공 여부를 보지 않는다. 그건 Colab이 측정할 결과이고, "
                "그 결과로 문항을 고르면 보고할 현상이 순환 논증이 된다. referee는 "
                "타당성만 본다: 두 모델이 4 condition을 반대 A/B 순서로 8/8 정답이어야 "
                "하고, 적대적 비평이 valid를 반환해야 통과."
            ),
        ),
        table(
            ["지표", "값"],
            [
                ["검수 대상 scenario", str(referee.get("n_scenarios", "—"))],
                ["통과", str(referee.get("n_accepted", "—"))],
                ["통과율", percent(referee.get("acceptance_rate"))],
                [
                    "referee",
                    ", ".join(row["model"] for row in referee.get("referees", [])),
                ],
                [
                    "주요 결함",
                    ", ".join(f"{k} {v}" for k, v in (referee.get("defects") or {}).items())
                    or "—",
                ],
            ],
        ),
    ]


def frontier_diagnostic_blocks() -> list[dict[str, Any]]:
    path = POOL_DIR / "frontier_intuitive" / "summary.json"
    if not path.is_file():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        block("heading_3", "참고 — frontier 직관 진단 (난이도 신호 아님)"),
        table(
            ["model", "effort", "n", "lure", "lure rate"],
            [
                [
                    row["model"].split("/")[-1],
                    row["effort"],
                    str(row["n"]),
                    str(row["lure"]),
                    percent(row["lure_rate"]),
                ]
                for row in rows
            ],
        ),
        block(
            "paragraph",
            (
                "이 값을 난이도로 읽으면 안 된다. referee 게이트가 두 frontier 모델이 "
                "hostile을 맞히는 항목만 통과시켰으므로 낮은 lure율은 설계상 당연하다. "
                "이전 v2가 frontier 기준으로 선별하다 문항이 1개로 줄었던 실패와 같은 "
                "축이며, v2가 선별 기준을 Qwen으로 옮긴 이유다."
            ),
        ),
    ]


def qwen_blocks(report: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        block("heading_3", "Qwen3.5 검증 (Colab, Base 체크포인트)"),
        block(
            "paragraph",
            (
                "행동 지표는 thinking off/on의 제한 생성(binary choice), margin은 "
                "teacher-forced logprob(lure) − logprob(correct)이다. 게이트는 "
                "confirmation split에서만 평가한다."
            ),
        ),
    ]
    margins = report.get("phenomenon", [])
    pooled = [row for row in margins if row.get("family") == "*" and row["split"] != "all"]
    if pooled:
        blocks.append(block("paragraph", "teacher-forced margin — 전체"))
        blocks.append(
            table(
                ["run", "split", "n", "mean margin", "lure 선호"],
                [
                    [
                        row["run"].split("_", 1)[-1],
                        row["split"],
                        str(row["n"]),
                        f"{row['mean_margin']:+.2f}",
                        percent(row["frac_lure_preferred"]),
                    ]
                    for row in pooled
                ],
            )
        )
    per_family = [
        row
        for row in margins
        if row.get("family") not in (None, "*") and row["split"] == "calibration"
    ]
    if per_family:
        blocks.append(
            block(
                "paragraph",
                "family는 표면 소재가 아니라 설계 레버다. calibration split 기준 "
                "(설계 판단에 쓸 수 있는 유일한 부분):",
            )
        )
        blocks.append(
            table(
                ["run", "family", "n", "mean margin", "lure 선호"],
                [
                    [
                        row["run"].split("_", 1)[-1],
                        row["family"],
                        str(row["n"]),
                        f"{row['mean_margin']:+.2f}",
                        percent(row["frac_lure_preferred"]),
                    ]
                    for row in sorted(
                        per_family, key=lambda r: (r["run"], -r["frac_lure_preferred"])
                    )
                ],
            )
        )
    rows = [
        row
        for row in report.get("behavioral", [])
        if row["split"] == "confirmation"
    ]
    if rows:
        blocks.append(
            table(
                ["model", "mode", "condition", "n", "lure rate", "accuracy"],
                [
                    [
                        row["model"].split("/")[-1],
                        row["mode"],
                        row["condition"],
                        str(row["n"]),
                        percent(row["lure_rate"]),
                        percent(row["accuracy"]),
                    ]
                    for row in rows
                ],
            )
        )
    for model, gates in (report.get("gates") or {}).items():
        blocks.append(block("paragraph", f"게이트 — {model}"))
        blocks.append(
            table(
                ["gate", "기준", "관측", "판정"],
                [
                    [
                        gate["gate"],
                        str(gate["threshold"]),
                        percent(gate["observed"]),
                        gate["status"],
                    ]
                    for gate in gates
                ],
            )
        )
    return blocks


def publish(args: argparse.Namespace) -> str:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    referee = json.loads((POOL_DIR / "referee_summary.json").read_text(encoding="utf-8"))
    marker = MARKER if not args.qwen_report else f"{MARKER}-QWEN{args.suffix}"
    if page_contains_marker(marker):
        return "present"
    if args.qwen_report:
        report = json.loads(Path(args.qwen_report).read_text(encoding="utf-8"))
        children = [
            block("heading_2", f"{marker} Goal-Affordance v2 — Qwen3.5 검증 결과"),
            *qwen_blocks(report),
            *frontier_diagnostic_blocks(),
        ]
    else:
        children = [
            *design_blocks(dataset, referee),
            block(
                "paragraph",
                (
                    "정본 설계: docs/goal_affordance_v2_design.md · 데이터: "
                    "src/mindscopex_analysis/data/goal_affordance_traps_v2.json · "
                    "생성/검수 아티팩트: results/goal_affordance_v2_scale/"
                ),
            ),
        ]
    for start in range(0, len(children), 90):
        request(
            "PATCH",
            f"{NOTION_API}/blocks/{PAGE_ID}/children",
            {"children": children[start : start + 90]},
        )
    return "updated"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-report", type=Path)
    parser.add_argument(
        "--suffix",
        default="",
        help="Marker suffix, so a later run can post an addendum instead of being skipped.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    status = publish(parse_args())
    print(f"https://www.notion.so/{PAGE_ID.replace('-', '')} | {status}")

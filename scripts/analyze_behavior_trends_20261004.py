"""Recheck development trap/clean pairs without treating repeats as new items."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUTPUT_JSON = ROOT / "results" / "behavior_trends_20261004.json"
OUTPUT_MD = ROOT / "results" / "behavior_trends_20261004.md"


def _load_rows(pattern: str) -> list[dict[str, Any]]:
    matches = sorted(RUNS.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one run for {pattern}, got {matches}")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def _summarize(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "correct": sum(row.get("answer_label") == "correct" for row in rows),
        "lure": sum(row.get("answer_label") == "lure" for row in rows),
        "other": sum(row.get("answer_label") not in {"correct", "lure"} for row in rows),
        "format_bad": sum(row.get("final_answer_format_ok") is False for row in rows),
        "reasoning": sum(row.get("reasoning_detected") is True for row in rows),
        "capped": sum(row.get("hit_max_tokens") is True for row in rows),
    }


def _tier(trap: dict[str, int], clean: dict[str, int]) -> str:
    invalid = trap["format_bad"] + clean["format_bad"]
    reasoning = trap["reasoning"] + clean["reasoning"]
    if reasoning:
        return "protocol_issue"
    lure_gap = trap["lure"] - clean["lure"]
    correct_gap = clean["correct"] - trap["correct"]
    if (
        trap["lure"] >= 6
        and clean["correct"] >= 6
        and lure_gap >= 3
        and correct_gap >= 3
        and invalid <= 1
    ):
        return "strong_development"
    if (
        trap["lure"] >= 3
        and clean["correct"] >= 3
        and lure_gap >= 2
        and correct_gap >= 2
        and invalid <= 2
    ):
        return "directional_development"
    if trap["lure"] >= 5 and clean["correct"] < 3:
        return "lure_only"
    if clean["correct"] >= 5 and trap["lure"] < 3:
        return "clean_only"
    return "no_pair_signal"


def _paired_success(
    trap_rows: list[dict[str, Any]], clean_rows: list[dict[str, Any]]
) -> int:
    trap_by_seed = {row["seed"]: row for row in trap_rows}
    clean_by_seed = {row["seed"]: row for row in clean_rows}
    if set(trap_by_seed) != set(clean_by_seed):
        raise ValueError("Trap and clean seeds do not match")
    return sum(
        trap_by_seed[seed].get("answer_label") == "lure"
        and clean_by_seed[seed].get("answer_label") == "correct"
        for seed in trap_by_seed
    )


def _display_name(pair_id: str) -> str:
    return (
        pair_id.removeprefix("frontier_synth_")
        .removeprefix("clean_twin_confirmation_")
        .removeprefix("structexp_v2_")
        .removesuffix("_rescue_v1")
    )


def main() -> None:
    old: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    new: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for size in ("9b", "27b"):
        for row in _load_rows(
            f"*_trap_clean_rescue_ab_{size}_20261004/artifacts/responses.json"
        ):
            if row["case_id"].endswith("__old_clean"):
                continue
            pair, condition = row["case_id"].rsplit("__", 1)
            old[(row["model_id"], pair.removesuffix("_ab"), condition)].append(row)
        v2_runs = sorted(
            RUNS.glob(
                "*_trap_clean_structural_v2_qwen_*_20261004/artifacts/responses.json"
            )
        )
        if len(v2_runs) != 3:
            raise ValueError(f"Expected three original v2 runs, got {v2_runs}")
        for path in v2_runs:
            for row in json.loads(path.read_text(encoding="utf-8")):
                if row["model_id"].casefold().endswith(size):
                    pair, condition = row["case_id"].rsplit("__", 1)
                    old[(row["model_id"], pair, condition)].append(row)
        for dataset in ("rescue", "v2"):
            for row in _load_rows(
                f"*_behavior_trend_{dataset}_{size}_20261004/artifacts/responses.json"
            ):
                pair, condition = row["case_id"].rsplit("__", 1)
                new[(row["model_id"], pair, condition)].append(row)

    pairs = sorted({(model, pair) for model, pair, _ in new})
    results = []
    for model, pair in pairs:
        old_trap = old[(model, pair, "trap")]
        old_clean = old[(model, pair, "clean")]
        new_trap = new[(model, pair, "trap")]
        new_clean = new[(model, pair, "clean")]
        if tuple(map(len, (old_trap, old_clean, new_trap, new_clean))) != (4, 4, 8, 8):
            raise ValueError(f"Unexpected repeat counts for {model} {pair}")
        old_t = _summarize(old_trap)
        old_c = _summarize(old_clean)
        new_t = _summarize(new_trap)
        new_c = _summarize(new_clean)
        results.append(
            {
                "model_id": model,
                "pair_id": pair,
                "display_name": _display_name(pair),
                "tier": _tier(new_t, new_c),
                "old": {"trap": old_t, "clean": old_c},
                "new": {"trap": new_t, "clean": new_c},
                "old_paired_success": _paired_success(old_trap, old_clean),
                "new_paired_success": _paired_success(new_trap, new_clean),
                "old_seeds": sorted({row["seed"] for row in old_trap}),
                "new_seeds": sorted({row["seed"] for row in new_trap}),
            }
        )
    payload = {
        "note": (
            "Tiers use only new seeds 80-87. Repeated generations are not independent "
            "semantic items; all pairs were development-selected. Counts include semantic "
            "labels, with format/reasoning/cap issues listed separately."
        ),
        "tiers": {
            "strong_development": (
                "trap lure >=6/8; clean correct >=6/8; "
                "both condition gaps >=3; <=1 format issue"
            ),
            "directional_development": (
                "trap lure >=3/8; clean correct >=3/8; "
                "both condition gaps >=2; <=2 format issues"
            ),
        },
        "pairs": results,
    }
    OUTPUT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Trap/clean 행동 경향 재검증 (2026-10-04)",
        "",
        "모든 문항은 **개발용 후보**다. 새 시드 80–87의 추론 OFF 자유 답변으로만 등급을 매겼다.",
        "동일 문항의 반복 8회는 서로 다른 문제 8개가 아니다. "
        "형식 오류·추론 누출·출력 잘림은 별도 표시한다.",
        "",
        "| 모델 | 쌍 | 기존 함정/대조 (각 4회) | 새 함정/대조 (각 8회) | "
        "같은 시드 양쪽 성공 | 등급 | 문제 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for item in results:
        old_t, old_c = item["old"]["trap"], item["old"]["clean"]
        new_t, new_c = item["new"]["trap"], item["new"]["clean"]
        issues = "/".join(
            str(new_t[key] + new_c[key]) for key in ("format_bad", "reasoning", "capped")
        )
        lines.append(
            f"| {item['model_id'].rsplit('-', 1)[-1]} | `{item['display_name']}` | "
            f"{old_t['lure']}/4 · {old_c['correct']}/4 | "
            f"{new_t['lure']}/8 · {new_c['correct']}/8 | "
            f"{item['new_paired_success']}/8 | {item['tier']} | {issues} |"
        )
    lines += [
        "",
        "표의 함정/대조 수는 각각 trap에서 **지정 함정답**, clean에서 **정답** 횟수다.",
        "같은 시드 양쪽 성공은 동일 seed의 trap이 함정답이고 clean은 정답인 횟수다.",
        "문제 열은 새 응답의 `형식 오류/추론 누출/출력 잘림` 횟수다.",
        "",
        "## 느슨하게 잡은 개발용 등급",
        "",
        "- 강한 후보: 새 8회 중 양쪽 6회 이상, 조건별 답 변화도 각각 3회 이상.",
        "- 방향 후보: 새 8회 중 양쪽 3회 이상, 조건별 답 변화도 각각 2회 이상.",
        "- 한쪽만 잘 되는 문항은 SAE/J-Lens의 양성 쌍으로 쓰지 않고 문장 개선 대상으로 둔다.",
        "- 이 기준은 탐색을 위한 분류이지 통계적 유의성이나 범용 feature 검증이 아니다.",
        "",
    ]
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"{OUTPUT_JSON}\n{OUTPUT_MD}")


if __name__ == "__main__":
    main()

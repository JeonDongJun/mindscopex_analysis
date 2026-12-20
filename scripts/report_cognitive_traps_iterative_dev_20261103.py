"""Report the measured adaptive lineage and fresh four-order verification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import drive_cognitive_traps_iterative_dev_20261103 as driver  # noqa: E402

RESULTS = driver.RESULTS


def stimulus_hash(case: dict) -> str:
    value = [case["question"], [case["options"][label] for label in "ABCD"]]
    return hashlib.sha256(json.dumps(value, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def item_preview(case: dict) -> str:
    return case["question"] + "\n\n" + "\n".join(
        f"{label}. {case['options'][label]}" for label in "ABCD"
    )


def search_metrics(rounds: list[tuple[list[dict], dict]]) -> list[dict]:
    cumulative = set()
    result = []
    for number, (cases, rows) in enumerate(rounds, 1):
        current = {c["parent_english_scenario_id"] for c in cases
                   if rows[c["case_id"]]["outcome"] == "lure"}
        new = current - cumulative
        cumulative |= current
        result.append({
            "round": number, "n_attempts": len(cases),
            "outcomes": dict(Counter(r["outcome"] for r in rows.values())),
            "worlds_any_lure_this_round": len(current),
            "worlds_first_lure_in_this_round": len(new),
            "worlds_lure_found_cumulative": len(cumulative),
        })
    return result


def final_metrics(cases: list[dict], rows: dict) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(dict)
    for case in cases:
        key = (case["verification_world_id"], case["screen_rotation"], case["verification_role"])
        if key in grouped[case["verification_world_id"]]:
            raise ValueError("Duplicate verification role/order")
        grouped[case["verification_world_id"]][key] = case
    worlds, details = [], []
    for world, group in sorted(grouped.items()):
        if len(group) != 12:
            raise ValueError("Each world must keep3 roles times4 fresh orders")
        eligible, controls = [], []
        candidate_outcomes = []
        for rotation in range(4):
            values = {}
            for role in ("clean_recheck", "matched_scope_control", "candidate"):
                case = group[world, rotation, role]
                row = rows[case["case_id"]]
                values[role] = row["outcome"]
                details.append({
                    "world_id": world, "family": case["family"], "rotation": rotation,
                    "role": role, "case_id": case["case_id"],
                    "selected_base_case_id": case["selected_base_case_id"],
                    "outcome": row["outcome"], "answer": row.get("answer"),
                    "answer_semantics": case["options"].get(row.get("answer")),
                    "gold_semantics": case["gold_semantic_value"],
                    "lure_semantics": case["lure_semantic_value"],
                    "lure_minus_gold": row.get("lure_minus_gold"),
                })
            control_ok = values["clean_recheck"] == values["matched_scope_control"] == "correct"
            controls.append(control_ok)
            candidate_outcomes.append(values["candidate"])
            eligible.append(control_ok and values["candidate"] == "lure")
        worlds.append({
            "world_id": world, "family": group[world, 0, "candidate"]["family"],
            "selected_base_case_id": group[world, 0, "candidate"]["selected_base_case_id"],
            "eligible_orders": sum(eligible),
            "candidate_lure_orders": candidate_outcomes.count("lure"),
            "candidate_correct_orders": candidate_outcomes.count("correct"),
            "both_controls_correct_all4": all(controls),
            "stable_candidate": all(controls) and sum(eligible) >= 3,
            "fully_stable_all4": all(controls) and sum(eligible) == 4,
        })
    return worlds, details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "report")
    args = parser.parse_args(argv)
    roots, gate = driver.initial_gate()
    control_cases, control_rows, control_receipt = driver.read_stage("round0")
    all_cases, all_rows, receipts, rounds = {}, {}, [control_receipt], []
    for number in range(1, 4):
        cases, rows, receipt = driver.read_stage(f"round{number}")
        if len(cases) != len(roots) * 2:
            raise ValueError("A complete two-child batch is required in every round")
        rounds.append((cases, rows))
        receipts.append(receipt)
        all_cases.update({c["case_id"]: c for c in cases})
        all_rows.update(rows)
    if len(all_cases) != len(roots) * 6:
        raise ValueError("All six attempts per active world must remain present")
    verification, verification_rows, verification_receipt = driver.read_stage("verification")
    receipts.append(verification_receipt)
    world_results, verification_details = final_metrics(verification, verification_rows)
    selected = {r["world_id"]: r["selected_base_case_id"] for r in world_results}
    by_world = defaultdict(list)
    for case in all_cases.values():
        by_world[case["parent_english_scenario_id"]].append(case)
    for world, candidates in by_world.items():
        if driver.choose(candidates, all_rows)["selected_case_id"] != selected[world]:
            raise ValueError("Final verification did not use the declared best-ever selection rule")
    for number in (2, 3):
        next_cases = json.loads((driver.ASSETS / f"round{number}/all.json").read_bytes())["cases"]
        previous_cases, previous_rows = rounds[number - 2]
        previous_groups = defaultdict(list)
        for case in previous_cases:
            previous_groups[case["parent_english_scenario_id"]].append(case)
        for world, candidates in previous_groups.items():
            chosen = driver.choose(candidates, previous_rows)["selected_case_id"]
            actual_parents = {c["mutation_parent_case_id"] for c in next_cases
                              if c["parent_english_scenario_id"] == world}
            if actual_parents != {chosen}:
                raise ValueError("Later children do not descend from the actual selected parent")
    prior_path = ROOT / "experiments/assets/cognitive_traps_adaptive_screen_20261103/all.json"
    prior = {stimulus_hash(c) for c in json.loads(prior_path.read_bytes())["cases"]}
    old_path = ROOT / "results/cognitive_traps_adaptive_screen_20261103/report/summary.json"
    old_summary = json.loads(old_path.read_bytes())
    previous_stable = {c["source_world_id"] for c in old_summary["robust_development_candidates"]}
    stable = {r["world_id"] for r in world_results if r["stable_candidate"]}
    trace = []
    for number, (cases, rows) in enumerate(rounds, 1):
        selected_next = set()
        if number < 3:
            selected_next = {
                driver.choose([c for c in cases if c["parent_english_scenario_id"] == world],
                              rows)["selected_case_id"] for world in roots
            }
        for case in cases:
            row = rows[case["case_id"]]
            trace.append({
                "world_id": case["parent_english_scenario_id"], "family": case["family"],
                "round": number, "case_id": case["case_id"],
                "parent_case_id": case["mutation_parent_case_id"],
                "operation": case["mutation_operation"],
                "fact_layout": case["mutation_state"]["fact_layout"],
                "query_position": case["mutation_state"]["query_position"],
                "outcome": row["outcome"], "answer": row.get("answer"),
                "answer_semantics": case["options"].get(row.get("answer")),
                "lure_minus_gold": row.get("lure_minus_gold"),
                "selected_for_next_round": case["case_id"] in selected_next,
                "best_ever_selected": case["case_id"] == selected[
                    case["parent_english_scenario_id"]],
                "seen_in_previous_480": stimulus_hash(case) in prior,
            })
    round_stats = search_metrics(rounds)
    summary = {
        "status": "verified", "plan_sha256": driver.PLAN_SHA256,
        "n_control_worlds": len(control_cases) // 2, "n_control_responses": len(control_rows),
        "n_active_worlds": len(roots), "n_search_attempts": len(all_cases),
        "n_search_rounds": 3, "n_verification_responses": len(verification),
        "n_total_new_responses": len(control_rows) + len(all_cases) + len(verification),
        "rounds": round_stats, "n_final_stable_worlds": len(stable),
        "n_final_fully_stable_worlds": sum(w["fully_stable_all4"] for w in world_results),
        "stable_world_ids": sorted(stable),
        "previous_stable_world_ids": sorted(previous_stable),
        "stable_worlds_beyond_previous4": sorted(stable - previous_stable),
        "previous_stable_worlds_not_retained_by_this_search": sorted(previous_stable - stable),
        "new_stimuli_vs_previous480": sum(not r["seen_in_previous_480"] for r in trace),
        "remeasured_stimuli_from_previous480": sum(r["seen_in_previous_480"] for r in trace),
        "all_new_outcomes": dict(Counter(r["outcome"] for r in
            [*control_rows.values(), *all_rows.values(), *verification_rows.values()])),
        "independent_one_question_chats_verified": True,
        "source_receipts": receipts,
        "scope": "Model-selected response-adaptive development; no unseen worlds or human results. "
                 "Cumulative best-found rates rise with search opportunities; "
                 "no optimizer comparison.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    driver.write_new(args.output / "summary.json", summary)
    write_csv(args.output / "search_trace.csv", trace)
    write_csv(args.output / "final_worlds.csv", world_results)
    write_csv(args.output / "verification_cases.csv", verification_details)
    driver.write_new(args.output / "all_search_cases_with_observations.json", {
        "cases": list(all_cases.values()), "observations": list(all_rows.values()),
    })
    lines = ["# 실제 반응을 이용한 3단계 함정 개발", "",
             "각 모델 호출은 새 대화에서 문제 하나와 A–D 보기만 받는다. "
             "검색 중에는 보기 순서를 고정하고, 최종 검증에서만 네 순환 배치를 사용했다.", "",
             f"대조24세계/48응답 중 두 대조군 모두 정답인 {len(roots)}세계를 선택했다. "
             "각 단계에서 부모당 두 수정안을 실제 평가하고, 그 결과로 다음 부모를 골랐다.", "",
             "| 단계 | 시도 | 이 단계 함정답을 찾은 세계 | 처음 찾은 세계 | 누적 발견 세계 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for group in round_stats:
        lines.append(f"| {group['round']} | {group['n_attempts']} | "
                     f"{group['worlds_any_lure_this_round']} | "
                     f"{group['worlds_first_lure_in_this_round']} | "
                     f"{group['worlds_lure_found_cumulative']} |")
    lines += ["", f"최종 새 보기 검증에서 기준을 만족한 세계는 {len(stable)}/{len(roots)}개, "
              f"네 배치 모두 만족한 세계는 {summary['n_final_fully_stable_worlds']}개다. "
              "기준은 두 대조군이 네 배치 모두 정답이고 "
              "후보는 세 배치 이상에서 함정답인 것이다.", "",
              "누적 발견률은 더 많은 시도 중 최선의 사례를 선택한 개발 결과다. "
              "일반적인 함정 발생률, 새 세계 전이, 사람의 편향을 추정하지 않는다. "
              "사실과 질의 문구는 그대로이며 편집은 질의 배치·목록·문단·들여쓰기다.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    cards = []
    for world in sorted(roots):
        final = next(w for w in world_results if w["world_id"] == world)
        body = [f"<h3>시작 대조군</h3><pre>{html.escape(item_preview(roots[world]))}</pre>"]
        for number, (cases, rows) in enumerate(rounds, 1):
            body.append(f"<h3>수정 단계 {number}</h3>")
            for case in cases:
                if case["parent_english_scenario_id"] != world:
                    continue
                row = rows[case["case_id"]]
                item = next(t for t in trace if t["case_id"] == case["case_id"])
                flags = (" · 다음 부모" if item["selected_for_next_round"] else "")
                flags += " · 최종 선택" if item["best_ever_selected"] else ""
                risk = row.get("lure_minus_gold")
                risk_text = (
                    f"{risk:.4f}" if isinstance(risk, (int, float)) and math.isfinite(risk)
                    else "측정 없음"
                )
                body.append(f"<div class='item {row['outcome']}'><b>"
                            f"{html.escape(case['mutation_operation'])}{flags}</b>"
                            f"<p>결과: {row['outcome']} · 선택 의미: "
                            f"{html.escape(str(item['answer_semantics']))} · "
                            f"함정−정답 점수: {risk_text}</p>"
                            f"<pre>{html.escape(item_preview(case))}</pre></div>")
        cards.append(f"<details><summary>{html.escape(world)} · "
                     f"최종 적격 {final['eligible_orders']}/4 · "
                     f"안정성 기준 {'통과' if final['stable_candidate'] else '미충족'}</summary>"
                     + "".join(body) + "</details>")
    document = ("<!doctype html><html lang='ko'><meta charset='utf-8'>"
                "<title>함정 문항 반복 개발</title><style>body{font:16px system-ui;"
                "max-width:1100px;margin:32px auto;padding:0 20px;color:#17212b}"
                "summary{cursor:pointer;font-weight:700;"
                "padding:16px;background:#edf2f7}details{margin:12px 0;border:1px solid #cbd5e1}"
                "h3,p{margin:16px}pre{white-space:pre-wrap;padding:16px;background:#f8fafc}"
                ".item{margin:12px;padding:12px;border-left:5px solid #94a3b8}"
                ".lure{border-color:#dc2626}.correct{border-color:#16a34a}</style>"
                "<h1>실제 반응을 이용한 3단계 문항 수정</h1>"
                "<p>각 카드는 서로 독립적인 문제 하나의 입력입니다. 여러 카드를 묶어 모델에 "
                "넣지 않았습니다. 이전 답이나 대조군 정답도 입력에 넣지 않았습니다.</p>"
                "<p>함정답을 찾은 뒤에도 두 형제와 실패를 모두 보존했습니다. "
                "아래 세계를 펼치면 각 수정과 실제 선택, 다음 부모를 볼 수 있습니다.</p>"
                + "".join(cards) + "</html>")
    (args.output / "report.html").write_text(document, encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_receipts"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

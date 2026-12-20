"""Trace every adaptive attempt and verify final discovery-only behavior pairs."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cognitive_traps_9b_rewrite_20261103 as engine  # noqa: E402
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grading  # noqa: E402
from scripts import drive_cognitive_traps_9b_rewrite_20261103 as controller  # noqa: E402

RESULT = controller.RESULT
ASSET = controller.ASSET


def csv_write(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluated_case(case, row, source_stage):
    return case | {
        "evaluation_status": "completed_9b_native_off",
        "evaluation_result": {
            "outcome": row["outcome"],
            "response": row["score_text"],
            "source_stage": source_stage,
            "raw_case_id": row["case_id"],
            "mode": "off",
            "max_new_tokens": 64,
            "model_receipt_sha256": sha(RESULT / "model_receipt.json"),
        },
    }


def stage(stage_id):
    header = json.loads((ASSET / stage_id / "all.json").read_text(encoding="utf-8"))
    rows = controller.read_rows(stage_id)
    for case in header["cases"]:
        row = rows[case["case_id"]]
        expected = grading.grade(
            case, row["score_text"], row["generated_ids"], row["generation_stop_ids"]
        )
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Independent grading mismatch")
        if row["prompt"]["messages"][1] != {"role": "user", "content": case["question"]}:
            raise ValueError("Actual model question differs")
    return header, rows


def ablation_report(output, worlds, verification, selected):
    """Measure a fixed, post-discovery position/layout crossing without reselection."""
    directory = RESULT / "position_ablation"
    if not (directory / "completion.json").exists():
        return None, {}
    completion = json.loads((directory / "completion.json").read_text())
    if sha(directory / "behavior.jsonl") != completion["behavior_sha256"]:
        raise ValueError("Ablation raw hash changed")
    cases = json.loads((directory / "all.json").read_text())["cases"]
    rows = {
        r["case_id"]: r
        for r in map(json.loads, (directory / "behavior.jsonl").read_text().splitlines())
    }
    strict = {w["scenario_id"] for w in worlds if w["confirmed_signature"]}
    if len(cases) != len(rows) or len(cases) != 3 * len(strict):
        raise ValueError("Ablation coverage differs")
    node_map = {n["source"]["scenario_id"]: n for n in selected}
    grouped = defaultdict(dict)
    for case in cases:
        row = rows[case["case_id"]]
        world = case["source_scenario_id"]
        role = case["rewrite_role"]
        if world not in strict or row["status"] != "ok":
            raise ValueError("Ablation selection or execution differs")
        node = node_map[world]
        original, _, query = engine.render(node)
        paragraph = original[len(query) + 1 :]
        bullets = engine.render(node, matched=True)[0][: -(len(query) + 1)]
        expected = {
            "paragraph_question_last": paragraph + "\n" + query,
            "bullets_question_first": query + "\n" + bullets,
            "paragraph_question_last_wrapper": (
                "Read the following item.\n" + paragraph + "\n" + query
            ),
        }[role]
        if case["question"] != expected or row["prompt"]["messages"][1]["content"] != expected:
            raise ValueError("Position-only ablation changed lexical content")
        grade = grading.grade(
            case, row["score_text"], row["generated_ids"], row["generation_stop_ids"]
        )
        if any(row[k] != v for k, v in grade.items()):
            raise ValueError("Ablation grading differs")
        grouped[world][role] = row
    cells = {}
    for label, role, old in (
        ("paragraph_first", "candidate", True),
        ("paragraph_last", "paragraph_question_last", False),
        ("bullets_first", "bullets_question_first", False),
        ("bullets_last", "matched_control", True),
        ("paragraph_last_wrapper", "paragraph_question_last_wrapper", False),
    ):
        source = verification if old else grouped
        cells[label] = dict(Counter(source[w][role]["outcome"] for w in strict))
    table = []
    robust_cases = []
    robust_inputs = []
    robust_worlds = []
    case_map = {(c["source_scenario_id"], c["rewrite_role"]): c for c in cases}
    for world in sorted(strict):
        group = grouped[world]
        robust = all(
            group[r]["outcome"] == "lure"
            for r in ("paragraph_question_last", "paragraph_question_last_wrapper")
        )
        table.append(
            {
                "scenario_id": world,
                "family": node_map[world]["source"]["family"],
                **{r + "_outcome": v["outcome"] for r, v in group.items()},
                **{r + "_response": v["score_text"] for r, v in group.items()},
                "question_position_robust": robust,
            }
        )
        if robust:
            robust_worlds.append(world)
            robust_cases.extend(
                evaluated_case(
                    engine.as_case(node_map[world], r), verification[world][r], "verification"
                )
                for r in ("source_control", "matched_control", "candidate", "wrapper_replication")
            )
            robust_cases.extend(
                evaluated_case(case_map[world, r], group[r], "position_ablation") for r in group
            )
            for r in (*verification[world].values(), *group.values()):
                robust_inputs.append({"case_id": r["case_id"], "messages": r["prompt"]["messages"]})
    result = {
        "n_selected_discovery_situations": len(strict),
        "additional_responses": len(rows),
        "cells": cells,
        "question_last_lure_with_neutral_wrapper": len(robust_worlds),
        "question_position_robust_worlds": robust_worlds,
        "selection_timing": "post-discovery; all29 selected before ablation; no retries",
        "scope": "Question position crossed with the paragraph/parenthesis layout bundle.",
    }
    json_write(output / "position_ablation_summary.json", result)
    csv_write(output / "position_ablation_worlds.csv", table)
    json_write(
        output / "position_robust_pairs.json",
        {
            "n_source_situations": len(robust_worlds),
            "n_cases": len(robust_cases),
            "selection_criterion": (
                "Both controls correct; candidate/wrapper lure at both positions."
            ),
            "cases": robust_cases,
        },
    )
    (output / "position_robust_inputs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in robust_inputs),
        encoding="utf-8",
    )
    return result, grouped


def main():
    output = RESULT / "report"
    output.mkdir(exist_ok=True)
    plan = json.loads((RESULT / "frozen_plan.json").read_text())
    if sha(RESULT / "model_receipt.json") != plan["prior_model_receipt_sha256"]:
        raise ValueError("Exact prior model receipt required")
    headers = {}
    raw = {}
    for name in ("round0", "round1", "round2", "round3", "verification"):
        headers[name], raw[name] = stage(name)
    nodes_by_round = {
        n: json.loads((ASSET / f"round{n}/nodes.json").read_text(encoding="utf-8"))["nodes"]
        for n in (1, 2, 3)
    }
    node_records = {}
    traces = []
    curves = []
    seen = set()
    excluded = []
    for n, nodes in nodes_by_round.items():
        eligible = []
        found = set()
        for node in nodes:
            engine.validate_node(node)
            case = engine.as_case(node)
            row = raw[f"round{n}"][case["case_id"]]
            valid = controller.semantically_eligible(node)
            node_records[node["node_id"]] = {"node": node, "row": row, "eligible": valid}
            record = {
                "round": n,
                "scenario_id": case["source_scenario_id"],
                "family": case["family"],
                "case_id": case["case_id"],
                "node_id": node["node_id"],
                "parent_node_id": node["parent_node_id"],
                "operation": node["last_operation"],
                "operation_chain": ",".join(h["operation"] for h in node["history"]),
                "semantic_eligible": valid,
                "response": row["score_text"],
                "outcome": row["outcome"],
                "mean_generated_logprob": row["mean_generated_logprob"],
                "gold": case["answer_spec"]["gold"]["canonical"],
                "lure": case["answer_spec"]["lure"]["canonical"],
                "question": case["question"],
            }
            traces.append(record)
            if valid:
                eligible.append(row)
                if row["outcome"] == "lure":
                    found.add(case["source_scenario_id"])
            else:
                excluded.append(
                    record
                    | {
                        "reason": (
                            "Base-rate late numerator restriction or following-record-header "
                            "reordering; conservative whole-template exclusion."
                        )
                    }
                )
            if n > 1:
                previous = [
                    record
                    for record in node_records.values()
                    if record["node"]["source"]["scenario_id"] == case["source_scenario_id"]
                    and record["node"]["round"] == n - 1
                ]
                expected = min(previous, key=lambda r: controller.rank(r["row"]))["node"]["node_id"]
                if node["parent_node_id"] != expected:
                    raise ValueError("Historical parent does not follow actual previous responses")
        new = found - seen
        seen |= found
        curves.append(
            {
                "round": n,
                "all_attempts": len(nodes),
                "qualified_attempts": len(eligible),
                "excluded_attempts": len(nodes) - len(eligible),
                "qualified_outcomes": dict(Counter(r["outcome"] for r in eligible)),
                "worlds_lure_this_round": len(found),
                "first_found_worlds": len(new),
                "cumulative_lure_worlds": len(seen),
            }
        )
    verification = defaultdict(dict)
    vcase = {}
    for case in headers["verification"]["cases"]:
        verification[case["source_scenario_id"]][case["rewrite_role"]] = raw["verification"][
            case["case_id"]
        ]
        vcase[case["case_id"]] = case
    selected = json.loads((ASSET / "verification/nodes.json").read_text(encoding="utf-8"))["nodes"]
    worlds = []
    confirmed = []
    selected_cases = []
    excerpts = []
    annotations = []
    base_previous = {
        r["case_id"]: r
        for r in map(
            json.loads,
            (controller.BASE / "runs/9b/behavior.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    exact_fresh = 0
    for case in headers["round0"]["cases"]:
        a = raw["round0"][case["case_id"]]
        b = base_previous[case["source_clean_case_id"]]
        exact_fresh += (
            a["generated_ids"] == b["generated_ids"]
            and a["prompt"]["input_ids"] == b["prompt"]["input_ids"]
        )
    for node in selected:
        world = node["source"]["scenario_id"]
        group = verification[world]
        expected = min(
            (
                r
                for r in node_records.values()
                if r["eligible"] and r["node"]["source"]["scenario_id"] == world
            ),
            key=lambda r: controller.rank(r["row"]),
        )
        if expected["node"]["node_id"] != node["node_id"]:
            raise ValueError("Final best-ever eligible selection mismatch")
        if not controller.semantically_eligible(node):
            raise ValueError("Excluded candidate was verified")
        outcomes = {role: r["outcome"] for role, r in group.items()}
        strict = all(
            outcomes[r] == "correct" for r in ("source_control", "matched_control")
        ) and all(outcomes[r] == "lure" for r in ("candidate", "wrapper_replication"))
        source_pair = outcomes["source_control"] == "correct" and outcomes["candidate"] == "lure"
        matched_pair = source_pair and outcomes["matched_control"] == "correct"
        row = {
            "scenario_id": world,
            "family": node["source"]["family"],
            "selected_node_id": node["node_id"],
            "selected_search_outcome": expected["row"]["outcome"],
            **{role + "_outcome": outcome for role, outcome in outcomes.items()},
            "source_control_pair": source_pair,
            "both_controls_pair": matched_pair,
            "confirmed_signature": strict,
            "question_first": node["state"]["question_first"],
            "operation_chain": ",".join(h["operation"] for h in node["history"]),
            "control_texts_identical": engine.as_case(node, "source_control")["question"]
            == engine.as_case(node, "matched_control")["question"],
            "candidate_exact_token_reproduction": group["candidate"]["generated_ids"]
            == expected["row"]["generated_ids"],
        }
        worlds.append(row)
        nodecases = [
            evaluated_case(engine.as_case(node, role), group[role], "verification")
            for role in ("source_control", "matched_control", "candidate", "wrapper_replication")
        ]
        selected_cases.extend(nodecases)
        if strict:
            confirmed.extend(nodecases)
            if len(excerpts) < 8:
                excerpts.append(
                    {
                        "scenario_id": world,
                        "family": row["family"],
                        "operation_chain": row["operation_chain"],
                        "cases": [
                            {
                                "role": c["rewrite_role"],
                                "question": c["question"],
                                "gold": c["answer_spec"]["gold"]["canonical"],
                                "response": group[c["rewrite_role"]]["score_text"],
                            }
                            for c in nodecases
                        ],
                    }
                )
        for case in nodecases:
            position = 0
            regions = []
            for segment in case["rendered_fact_segments"]:
                start = case["question"].find(segment["text"], position)
                if start < 0:
                    raise ValueError("Missing source-mapped fact span")
                end = start + len(segment["text"])
                position = end
                regions.append(
                    {
                        "kind": "fact",
                        "char_start": start,
                        "char_end": end,
                        "source_atoms": segment["source_atoms"],
                    }
                )
            query_start = case["question"].find(case["query"])
            if query_start < 0:
                raise ValueError("Missing target query span")
            regions.append(
                {
                    "kind": "query",
                    "char_start": query_start,
                    "char_end": query_start + len(case["query"]),
                }
            )
            annotations.append(
                {"case_id": case["case_id"], "regions": regions, "activations_collected": False}
            )
    families = []
    for family in dict.fromkeys(w["family"] for w in worlds):
        subset = [w for w in worlds if w["family"] == family]
        families.append(
            {
                "family": family,
                "n_source_situations": len(subset),
                "source_control_pair": sum(w["source_control_pair"] for w in subset),
                "both_controls_pair": sum(w["both_controls_pair"] for w in subset),
                "confirmed_signature": sum(w["confirmed_signature"] for w in subset),
                "confirmed_question_at_end": sum(
                    w["confirmed_signature"] and not w["question_first"] for w in subset
                ),
            }
        )
    summary = {
        "status": "complete",
        "n_source_discovery_situations": len(worlds),
        "fresh_source_controls_correct": sum(
            r["outcome"] == "correct" for r in raw["round0"].values()
        ),
        "exact_fresh_control_prompt_and_generated_id_reproductions": exact_fresh,
        "search_attempts": len(traces),
        "qualified_search_attempts": len(traces) - len(excluded),
        "semantic_exclusions": len(excluded),
        "rounds": curves,
        "final_source_control_pairs": sum(w["source_control_pair"] for w in worlds),
        "final_both_controls_pairs": sum(w["both_controls_pair"] for w in worlds),
        "confirmed_signatures": sum(w["confirmed_signature"] for w in worlds),
        "confirmed_question_at_end": sum(
            w["confirmed_signature"] and not w["question_first"] for w in worlds
        ),
        "controls_with_identical_text": sum(w["control_texts_identical"] for w in worlds),
        "selected_candidate_exact_token_reproductions": sum(
            w["candidate_exact_token_reproduction"] for w in worlds
        ),
        "total_new_responses": sum(len(v) for v in raw.values()),
        "all_stage_outcomes": {
            name: dict(Counter(r["outcome"] for r in rows.values())) for name, rows in raw.items()
        },
        "held_out_sources_modified_or_queried": 0,
        "model_receipt_sha256": sha(RESULT / "model_receipt.json"),
        "scope": (
            "Model-selected adaptive discovery only; no held-out or human generalization, "
            "no SAE activation or causal feature claim."
        ),
    }
    ablation, ablation_rows = ablation_report(output, worlds, verification, selected)
    if ablation:
        summary["position_ablation"] = ablation
        summary["total_new_responses_including_ablation"] = (
            summary["total_new_responses"] + ablation["additional_responses"]
        )
    json_write(output / "summary.json", summary)
    json_write(output / "examples.json", excerpts)
    json_write(
        output / "selected_all_cases.json",
        {"n_cases": len(selected_cases), "cases": selected_cases},
    )
    json_write(
        output / "confirmed_pairs.json",
        {
            "n_source_situations": summary["confirmed_signatures"],
            "n_cases": len(confirmed),
            "selection_criterion": "Both controls correct and candidate/neutral wrapper lure.",
            "question_position_generalization_established": False,
            "cases": confirmed,
        },
    )
    json_write(
        output / "all_search_candidates.json",
        {
            "n_cases": len(traces),
            "cases": [
                evaluated_case(
                    engine.as_case(n), node_records[n["node_id"]]["row"], f"round{index}"
                )
                | {"semantic_eligible": node_records[n["node_id"]]["eligible"]}
                for index, nodes in nodes_by_round.items()
                for n in nodes
            ],
            "semantic_excluded_case_ids": [r["case_id"] for r in excluded],
        },
    )
    csv_write(output / "search_trace.csv", traces)
    csv_write(output / "worlds.csv", worlds)
    csv_write(output / "families.csv", families)
    csv_write(output / "semantic_exclusions.csv", excluded)
    (output / "region_annotations.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in annotations)
    )
    system = (
        "Answer the question. Give only your final answer as a short phrase or number, "
        "with the appropriate unit when applicable. Do not include an explanation."
    )
    (output / "confirmed_inputs.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "case_id": c["case_id"],
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": c["question"]},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
            for c in confirmed
        ),
        encoding="utf-8",
    )
    lines = [
        "# 9B reference-guided English rewrites",
        "",
        "175개 발견용 대조군에서 시작해 "
        f"{summary['total_new_responses']}회 새 OFF 응답을 생성했다.",
        "25개 구성/분기 시도는 보수적인 의미 기준에서 제외하되 원문·응답을 보존했다.",
        "",
        "| 반복 | 전체/의미 적격 시도 | 해당 회차 함정답 발견 상황 | 누적 발견 상황 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in curves:
        lines.append(
            f"| {r['round']} | {r['all_attempts']}/{r['qualified_attempts']} | "
            f"{r['worlds_lure_this_round']} | {r['cumulative_lure_worlds']} |"
        )
    lines += [
        "",
        f"최종 원래 대조정답+함정답은 {summary['final_source_control_pairs']}/175, "
        f"두 대조 모두 정답+함정답은 {summary['final_both_controls_pairs']}/175, "
        f"중립 문구 변형도 함정답인 엄격 서명은 {summary['confirmed_signatures']}/175다.",
        f"엄격 서명 중 질문이 문항 끝에 있는 사례는 {summary['confirmed_question_at_end']}개다.",
        "표현/질문 위치 효과를 오류의 인과 feature로 해석하지 않는다. "
        "반복 탐색으로 고른 발견용 자료이며 새 상황 일반화가 아니다.",
        "",
        "| 유형 | 발견용 상황 | 원대조+함정 | 두대조+함정 | 중립변형까지 유지 | 질문 끝 유지 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in families:
        lines.append(
            f"| {r['family']} | {r['n_source_situations']} | {r['source_control_pair']} | "
            f"{r['both_controls_pair']} | {r['confirmed_signature']} | "
            f"{r['confirmed_question_at_end']} |"
        )
    if ablation:
        lines += ["", "질문 위치/레이아웃 추가 검증: 29개 상황에서 87회 새 응답.", ""]
        lines += [f"- {label}: {counts}" for label, counts in ablation["cells"].items()]
        lines += [
            "",
            "질문을 끝으로 옮긴 경우와 그 중립 문구 변형에서 모두 함정답이 유지된 상황: "
            f"{ablation['question_last_lure_with_neutral_wrapper']}/29.",
            "두 레이아웃은 문단/목록 및 괄호 처리의 묶음이며, 그 개별 효과는 분리하지 않았다.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    e = html.escape
    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>9B rewrite iteration trace</title><style>"
        "body{max-width:1150px;margin:30px auto;padding:0 16px;font:16px/1.5 system-ui}"
        "details{padding:12px;border:1px solid #ddd;border-radius:7px;margin:10px 0}"
        "summary{cursor:pointer;font-weight:bold}"
        "pre{white-space:pre-wrap;font:inherit;background:#f6f7fa;padding:12px}"
        "table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ddd;padding:8px}</style>",
        "<h1>9B · 문헌 기반 영어 함정 강화</h1>",
        "<p>발견용 175상황, 검색 1,400시도 중 1,375적격. "
        f"최종 엄격 서명 {summary['confirmed_signatures']}개. 일반화/SAE 실험은 미실행.</p>",
        "<p>최종 29개는 모두 질문이 앞에 있는 형태다. 아래 추가 검증과 함께 해석해야 한다.</p>",
    ]
    if ablation:
        parts.append("<h2>질문 위치 × 레이아웃 추가 검증</h2><ul>")
        parts += [
            f"<li>{e(label)}: {e(str(counts))}</li>" for label, counts in ablation["cells"].items()
        ]
        parts.append(
            "</ul><p>질문 끝 및 중립 문구 변형까지 함정답 유지: "
            f"{ablation['question_last_lure_with_neutral_wrapper']}/29. "
            "질문 위치 외 레이아웃/괄호의 개별 효과는 분리하지 않았다.</p>"
        )
    worldmap = {w["scenario_id"]: w for w in worlds}
    for family in dict.fromkeys(w["family"] for w in worlds):
        parts.append(f"<details><summary>{e(family)}</summary>")
        for node in selected:
            if node["source"]["family"] != family:
                continue
            world = node["source"]["scenario_id"]
            record = worldmap[world]
            group = verification[world]
            parts.append(
                f"<details><summary>{e(world)} · 엄격 서명 "
                f"{record['confirmed_signature']}</summary>"
                f"<p>{e(record['operation_chain'])}</p>"
            )
            for role in ("source_control", "matched_control", "candidate", "wrapper_replication"):
                c = engine.as_case(node, role)
                r = group[role]
                parts.append(
                    f"<details><summary>{e(role)}: {e(r['outcome'])} · "
                    f"{e(r['score_text'])}</summary><pre>{e(c['question'])}</pre></details>"
                )
            if world in ablation_rows:
                parts.append("<details><summary>질문 위치/레이아웃 추가 응답</summary>")
                for role, r in ablation_rows[world].items():
                    text = r["prompt"]["messages"][1]["content"]
                    parts.append(
                        f"<details><summary>{e(role)}: {e(r['outcome'])} · "
                        f"{e(r['score_text'])}</summary><pre>{e(text)}</pre></details>"
                    )
                parts.append("</details>")
            attempts = [t for t in traces if t["scenario_id"] == world]
            parts.append("<details><summary>8차례 실제 시도와 실패</summary>")
            for t in attempts:
                parts.append(
                    f"<details><summary>R{t['round']} {e(t['operation'])} · "
                    f"{e(t['outcome'])} · 의미 적격 {t['semantic_eligible']}</summary>"
                    f"<pre>{e(t['question'])}</pre>"
                    f"<p>실제 응답: {e(t['response'])}</p></details>"
                )
            parts.append("</details></details>")
        parts.append("</details>")
    (output / "report.html").write_text("".join(parts) + "</html>\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

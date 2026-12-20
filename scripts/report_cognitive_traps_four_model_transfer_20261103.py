"""Regrade all fixed transfer runs and compare paired, control-conditioned outcomes."""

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
from scripts import cognitive_traps_9b_rewrite_score_20261103 as grader  # noqa: E402
from scripts import review_cognitive_traps_four_model_transfer_20261103 as secondary  # noqa: E402

RESULT = ROOT / "results/cognitive_traps_four_model_transfer_20261103"
ASSET = ROOT / "experiments/assets/cognitive_traps_four_model_transfer_20261103"
MODELS = ("2b", "9b", "27b", "35ba3b")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def possible(row, outcome):
    if row["outcome"] != "manual_review":
        return row["outcome"] == outcome
    return outcome in row["semantic_review"]["possible_outcomes"]


def signature(group, include_original=False, upper=False):
    check = possible if upper else lambda row, outcome: row["outcome"] == outcome
    roles = ("source_control",) if include_original else ("source_control", "matched_control")
    lure_roles = ("original_trap",) if include_original else ("candidate", "wrapper_replication")
    return all(check(group[r], "correct") for r in roles) and all(
        check(group[r], "lure") for r in lure_roles
    )


def world_metrics(group):
    source = group["source_control"]["outcome"] == "correct"
    matched = group["matched_control"]["outcome"] == "correct"
    candidate = group["candidate"]["outcome"] == "lure"
    return {
        "source_correct": source,
        "both_controls_correct": source and matched,
        "original_source_pair": source and group["original_trap"]["outcome"] == "lure",
        "rewritten_source_pair": source and candidate,
        "rewritten_both_controls_pair": source and matched and candidate,
        "original_correct_to_lure_given_both_controls": source
        and matched
        and candidate
        and group["original_trap"]["outcome"] == "correct",
        "original_lure_to_correct_given_both_controls": source
        and matched
        and group["original_trap"]["outcome"] == "lure"
        and group["candidate"]["outcome"] == "correct",
        "strict_signature": signature(group),
        "possible_strict_signature": signature(group, upper=True),
        "position_robust_signature": signature(group)
        and all(
            r in group and group[r]["outcome"] == "lure"
            for r in ("paragraph_question_last", "paragraph_question_last_wrapper")
        ),
    }


def subset_summary(worlds, groups):
    selected = [world_metrics(groups[w]) for w in worlds]
    fields = (
        "source_correct",
        "both_controls_correct",
        "original_source_pair",
        "rewritten_source_pair",
        "rewritten_both_controls_pair",
        "original_correct_to_lure_given_both_controls",
        "original_lure_to_correct_given_both_controls",
        "strict_signature",
        "possible_strict_signature",
        "position_robust_signature",
    )
    result = {"n_situations": len(selected)} | {
        field: sum(row[field] for row in selected) for field in fields
    }
    denominator = result["both_controls_correct"]
    result["strict_rate_given_both_controls_correct"] = (
        result["strict_signature"] / denominator if denominator else None
    )
    return result


def load_run(key, cases, public, plan):
    folder = RESULT / "runs" / key
    raw = (folder / "behavior.jsonl").read_bytes()
    complete = json.loads((folder / "completion.json").read_text())
    receipt = json.loads((folder / "run_receipt.json").read_text())
    if sha(raw) != complete["behavior_sha256"] or complete["n_rows"] != 962:
        raise ValueError("Full hash-verified actual run required")
    if receipt["dataset_sha256"] != plan["dataset_sha256"]:
        raise ValueError("Model consumed different data")
    rows = {r["case_id"]: r for r in map(json.loads, raw.splitlines())}
    if len(rows) != 962 or rows.keys() != cases.keys():
        raise ValueError("Model coverage differs")
    for cid, row in rows.items():
        if row["status"] != "ok" or row["prompt"]["messages"] != public[cid]:
            raise ValueError("Actual public prompt or generation differs")
        expected = grader.grade(
            cases[cid], row["score_text"], row["generated_ids"], row["generation_stop_ids"]
        )
        if any(row[k] != value for k, value in expected.items()):
            raise ValueError("Frozen semantic regrade differs")
        row["frozen_outcome"] = row["outcome"]
        row["frozen_semantic_review"] = row["semantic_review"]
        row["posthoc_review"] = secondary.review(cases[cid], row)
        if row["posthoc_review"]:
            reviewed = row["posthoc_review"]
            row["outcome"] = reviewed["outcome"]
            row["semantic_review"] = row["semantic_review"] | {
                "outcome": reviewed["outcome"],
                "reason": reviewed["reason"],
                "possible_outcomes": [reviewed["outcome"]],
            }
    return rows


def main():
    data = json.loads((ASSET / "all.json").read_text())
    cases = {c["case_id"]: c for c in data["cases"]}
    public = {
        r["case_id"]: r["messages"]
        for r in map(json.loads, (ASSET / "inputs.jsonl").read_text().splitlines())
    }
    plan = json.loads((RESULT / "frozen_plan.json").read_text())
    freeze = json.loads((RESULT / "posthoc_review_rules_freeze.json").read_text())
    if sha(Path(secondary.__file__).read_bytes()) != freeze["source_sha256"]:
        raise ValueError("Secondary post-hoc review rules changed")
    if sha((ASSET / "all.json").read_bytes()) != plan["dataset_sha256"]:
        raise ValueError("Frozen panel changed")
    rows = {key: load_run(key, cases, public, plan) for key in MODELS}
    grouped = {key: defaultdict(dict) for key in MODELS}
    flat = []
    for key, records in rows.items():
        for cid, row in records.items():
            case = cases[cid]
            grouped[key][case["source_scenario_id"]][case["rewrite_role"]] = row
            flat.append(
                {
                    "model_key": key,
                    "scenario_id": case["source_scenario_id"],
                    "family": case["family"],
                    "case_id": cid,
                    "role": case["rewrite_role"],
                    "outcome": row["outcome"],
                    "frozen_outcome": row["frozen_outcome"],
                    "posthoc_review_reason": (row["posthoc_review"] or {}).get("reason", ""),
                    "response": row["score_text"],
                    "possible_outcomes": ",".join(row["semantic_review"]["possible_outcomes"]),
                    "gold": case["answer_spec"]["gold"]["canonical"],
                    "lure": case["answer_spec"]["lure"]["canonical"],
                    "truncated": row["truncated"],
                    "eos_terminated": row["eos_terminated"],
                }
            )
    worlds = list(grouped["9b"])
    family = {c["source_scenario_id"]: c["family"] for c in cases.values()}
    common = [
        w
        for w in worlds
        if all(world_metrics(grouped[k][w])["both_controls_correct"] for k in MODELS)
    ]
    common_source = [
        w
        for w in worlds
        if all(grouped[k][w]["source_control"]["outcome"] == "correct" for k in MODELS)
    ]
    summaries = {}
    role_table = []
    family_table = []
    world_table = []
    for key in MODELS:
        frozen_groups = {
            world: {
                role: row
                | {
                    "outcome": row["frozen_outcome"],
                    "semantic_review": row["frozen_semantic_review"],
                }
                for role, row in group.items()
            }
            for world, group in grouped[key].items()
        }
        summaries[key] = {
            "n_responses": 962,
            "outcomes": dict(Counter(r["outcome"] for r in rows[key].values())),
            "frozen_protocol_outcomes": dict(
                Counter(r["frozen_outcome"] for r in rows[key].values())
            ),
            "posthoc_explicit_reviews": sum(bool(r["posthoc_review"]) for r in rows[key].values()),
            "frozen_protocol_all175": subset_summary(worlds, frozen_groups),
            "all175": subset_summary(worlds, grouped[key]),
            "fixed_prior9b29": subset_summary(data["fixed_prior_9b_strict_worlds"], grouped[key]),
            "fixed_prior9b4": subset_summary(
                data["fixed_prior_9b_position_robust_worlds"], grouped[key]
            ),
            "common_both_controls": subset_summary(common, grouped[key]),
            "common_source_control": subset_summary(common_source, grouped[key]),
        }
        for role in data["role_counts"]:
            items = [r for r in rows[key].values() if r["rewrite_role"] == role]
            counts = Counter(r["outcome"] for r in items)
            role_table.append(
                {
                    "model_key": key,
                    "role": role,
                    "n": len(items),
                    "correct_min": counts["correct"],
                    "correct_max": sum(possible(r, "correct") for r in items),
                    "lure_min": counts["lure"],
                    "lure_max": sum(possible(r, "lure") for r in items),
                    "manual_review": counts["manual_review"],
                    "other_incorrect": counts["other_incorrect"],
                }
            )
        for f in dict.fromkeys(family.values()):
            family_table.append(
                {"model_key": key, "family": f}
                | subset_summary([w for w in worlds if family[w] == f], grouped[key])
            )
        for world in worlds:
            world_table.append(
                {
                    "model_key": key,
                    "scenario_id": world,
                    "family": family[world],
                    **world_metrics(grouped[key][world]),
                    **{
                        role + "_outcome": row["outcome"]
                        for role, row in grouped[key][world].items()
                    },
                }
            )
    old = ROOT / "results/cognitive_traps_9b_rewrite_20261103"
    previous = {}
    for path in (
        old / "stages/verification/behavior.jsonl",
        old / "position_ablation/behavior.jsonl",
    ):
        previous.update({r["case_id"]: r for r in map(json.loads, path.read_text().splitlines())})
    original = {
        r["case_id"]: r
        for r in map(
            json.loads,
            (
                ROOT
                / "results/cognitive_traps_open_response_2b9b_off_20261103/runs/9b/behavior.jsonl"
            )
            .read_text()
            .splitlines(),
        )
    }
    reproductions = []
    for cid, case in cases.items():
        before = (
            original[case["source_original_case_id"]]
            if case["rewrite_role"] == "original_trap"
            else previous[cid]
        )
        now = rows["9b"][cid]
        if before["prompt"]["messages"] != now["prompt"]["messages"]:
            raise ValueError("Prior9B comparison does not have identical public inputs")
        before_grade = grader.grade(
            case, before["score_text"], before["generated_ids"], before["generation_stop_ids"]
        )
        before_review = secondary.review(case, before | before_grade)
        before_outcome = before_review["outcome"] if before_review else before_grade["outcome"]
        reproductions.append(
            {
                "case_id": cid,
                "scenario_id": case["source_scenario_id"],
                "role": case["rewrite_role"],
                "same_input_ids": before["prompt"]["input_ids"] == now["prompt"]["input_ids"],
                "same_generated_ids": before["generated_ids"] == now["generated_ids"],
                "previous_response": before["score_text"],
                "new_response": now["score_text"],
                "previous_raw_outcome": before["outcome"],
                "previous_frozen_outcome": before_grade["outcome"],
                "previous_outcome": before_outcome,
                "new_outcome": now["outcome"],
            }
        )
    intersections = {
        "all_model_strict_worlds": [
            w for w in worlds if all(signature(grouped[k][w]) for k in MODELS)
        ],
        "other_models_transfer_of_prior9b29": {
            key: [w for w in data["fixed_prior_9b_strict_worlds"] if signature(grouped[key][w])]
            for key in MODELS
        },
    }
    summary = {
        "status": "complete",
        "n_total_responses": 3848,
        "n_cases_per_model": 962,
        "n_base_situations": 175,
        "n_common_both_controls_correct": len(common),
        "common_both_controls_worlds": common,
        "n_common_source_correct": len(common_source),
        "models": summaries,
        "intersections": intersections,
        "9b_L4_to_G4_reproduction": {
            "n_same_public_inputs": 962,
            "n_same_input_ids": sum(r["same_input_ids"] for r in reproductions),
            "n_same_generated_ids": sum(r["same_generated_ids"] for r in reproductions),
            "n_same_outcomes": sum(
                r["previous_outcome"] == r["new_outcome"] for r in reproductions
            ),
        },
        "all_model_input_ids_identical": all(
            rows[key][cid]["prompt"]["input_ids"] == rows["9b"][cid]["prompt"]["input_ids"]
            for key in MODELS
            for cid in cases
        ),
        "scope": (
            "Fixed9B-selected discovery transfer, not held-out/human or parameter-only scaling."
        ),
        "uncertainty_note": "Min/max are possible semantic readings, not confidence intervals.",
        "posthoc_review": freeze,
    }
    output = RESULT / "report"
    output.mkdir(exist_ok=True)
    dump(output / "summary.json", summary)
    analysis_pairs = {}
    for key in MODELS:
        selected_worlds = [w for w in worlds if signature(grouped[key][w])]
        selected_cases = []
        for world in selected_worlds:
            for role in ("source_control", "matched_control", "candidate", "wrapper_replication"):
                row = grouped[key][world][role]
                selected_cases.append(
                    cases[row["case_id"]]
                    | {
                        "evaluation_status": "completed_fixed_four_model_transfer",
                        "evaluation_result": {
                            "model_key": key,
                            "outcome": row["outcome"],
                            "frozen_outcome": row["frozen_outcome"],
                            "response": row["score_text"],
                            "posthoc_review": row["posthoc_review"],
                        },
                    }
                )
        analysis_pairs[key] = {
            "n_situations": len(selected_worlds),
            "n_cases": len(selected_cases),
            "worlds": selected_worlds,
            "cases": selected_cases,
        }
    dump(
        output / "analysis_pairs_by_model.json",
        {
            "selection": "Post-evaluation analysis subsets; not independent benchmark splits.",
            "criterion": "Both controls correct and candidate/neutral wrapper designated lure.",
            "models": analysis_pairs,
        },
    )
    csv_write(output / "responses.csv", flat)
    adjudications = [
        {"model_key": key, "case_id": cid, **row["posthoc_review"]}
        for key, records in rows.items()
        for cid, row in records.items()
        if row["posthoc_review"]
    ]
    csv_write(output / "response_adjudications.csv", adjudications)
    csv_write(output / "roles.csv", role_table)
    csv_write(output / "families.csv", family_table)
    # Some worlds lack the optional position cells: supply the union of fields.
    all_fields = dict.fromkeys(field for row in world_table for field in row)
    csv_write(output / "worlds.csv", [{f: r.get(f, "") for f in all_fields} for r in world_table])
    csv_write(output / "9b_hardware_reproduction.csv", reproductions)
    csv_write(output / "remaining_review.csv", [r for r in flat if r["outcome"] == "manual_review"])
    e = html.escape
    header = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>CT-OR four-model transfer</title><style>",
        "body{max-width:1250px;margin:30px auto;padding:0 16px;font:16px/1.6 system-ui}",
        "table{border-collapse:collapse;width:100%;margin:18px 0}",
        "td,th{border:1px solid #ccc;padding:7px;text-align:left}",
        "details{padding:10px;border:1px solid #ddd;margin:10px 0;border-radius:6px}",
        "summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;font:inherit}",
        "</style><h1>CT-OR · 2B / 9B / 27B / 35B-A3B</h1>",
        "<p>동일한 발견용 175상황, 모델별 962입력, 전체 3,848응답. "
        "OFF / BF16 / greedy / SDPA / 64토큰 / 동일 G4 GPU.</p>",
        "<p>기존 9B 응답으로 선별된 고정 자료다. "
        "새 모델 결과를 보고 문항을 재선별하지 않았다. 35B-A3B는 MoE다.</p>",
        "<p>아래 표는 명확한 동의 표현의 사후 의미 검토를 포함한다. "
        "원래 동결 채점은 raw와 summary.json의 frozen_protocol 항목에 보존했다. "
        "False/Nothing/Nothing follows 등 모호한 답은 계속 유보했다.</p>",
    ]
    lines = [
        "# CT-OR four-model transfer",
        "",
        "동일한 175상황 / 모델별 962입력 / OFF.",
        "",
        "| 모델 | 두 대조 정답 | 기존 함정+원대조 | 수정 함정+원대조 | "
        "엄격 서명 | 고정29 중 엄격 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    header.append(
        "<table><tr><th>모델</th><th>두 대조 정답</th><th>기존 함정+원대조</th>"
        "<th>수정 함정+원대조</th><th>엄격 서명</th><th>고정29 중 엄격</th></tr>"
    )
    for key in MODELS:
        s = summaries[key]["all175"]
        values = [
            key,
            s["both_controls_correct"],
            s["original_source_pair"],
            s["rewritten_source_pair"],
            s["strict_signature"],
            summaries[key]["fixed_prior9b29"]["strict_signature"],
        ]
        header.append("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in values) + "</tr>")
        lines.append("| " + " | ".join(str(v) for v in values) + " |")
    header.append(
        "</table><p>엄격 서명: 원대조/표현 대조 정답, 후보/중립 문구 모두 지정 함정답. "
        "모호한 응답은 확정 성공에서 제외한다.</p>"
    )
    header.append(
        f"<p>네 모델 공통 두 대조 정답 상황: {len(common)}개. "
        "이 교집합의 비교는 summary.json의 common_both_controls에 있다.</p>"
    )
    header.append(
        "<h2>미리 고정한 부분집합과 공통 대조군</h2><table>"
        "<tr><th>모델</th><th>기존 9B의 29개 중 확정 함정 쌍</th>"
        "<th>기존 9B의 4개 중 위치 검증까지 유지</th>"
        "<th>공통 대조군에서 확정 함정 쌍</th></tr>"
    )
    for key in MODELS:
        s = summaries[key]
        values = [
            key,
            f"{s['fixed_prior9b29']['strict_signature']}/29",
            f"{s['fixed_prior9b4']['position_robust_signature']}/4",
            f"{s['common_both_controls']['strict_signature']}/{len(common)}",
        ]
        header.append("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in values) + "</tr>")
    header.append(
        "</table><p>부분집합은 이전 9B 결과에서 고정했다. "
        "9B 수치는 발견용 재현이며, 다른 모델의 수치는 고정 문항에 대한 전이다.</p>"
    )
    lines += [
        "",
        f"공통 두 대조 정답 상황: {len(common)}개.",
        "",
        "질문 위치 검증/고정4/유형별 상세 결과와 불확실성은 summary.json과 CSV 참조.",
        "9B로 고른 자료이므로 9B 수치는 발견용 재현이고, 다른 모델은 고정 문항 전이다.",
    ]
    for f in dict.fromkeys(family.values()):
        header.append(f"<details><summary>{e(f)}</summary>")
        for world in worlds:
            if family[world] != f:
                continue
            header.append(f"<details><summary>{e(world)}</summary>")
            related = [c for c in cases.values() if c["source_scenario_id"] == world]
            for case in related:
                cid = case["case_id"]
                header.append(
                    f"<details><summary>{e(case['rewrite_role'])}</summary>"
                    f"<pre>{e(case['question'])}</pre><p>"
                    f"정답 / Gold: {e(case['answer_spec']['gold']['canonical'])}</p><table>"
                    "<tr><th>모델</th><th>실제 답</th><th>판정</th></tr>"
                )
                for key in MODELS:
                    row = rows[key][cid]
                    header.append(
                        f"<tr><td>{e(key)}</td><td>{e(row['score_text'])}</td>"
                        f"<td>{e(row['outcome'])}</td></tr>"
                    )
                header.append("</table></details>")
            header.append("</details>")
        header.append("</details>")
    (output / "report.html").write_text("".join(header) + "</html>\n", encoding="utf-8")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "models": summaries,
                "9b_reproduction": summary["9b_L4_to_G4_reproduction"],
            }
        )
    )


if __name__ == "__main__":
    main()

"""Regrade preserved CT-OR responses and report model/condition/situation contrasts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import adjudicate_cognitive_traps_open_response_eval_20261103 as semantic  # noqa: E402
from scripts import score_cognitive_traps_open_response_20261103 as scorer  # noqa: E402

DEFAULT_RESULT = ROOT / "results/cognitive_traps_open_response_2b9b_off_20261103"
DATA = ROOT / "experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json"
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_file(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_overrides(result):
    path = result / "response_adjudications.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = {}
    for row in rows:
        key = row["model_key"], row["case_id"]
        if key in values or row["final_outcome"] not in {"correct", "lure", "other_incorrect"}:
            raise ValueError("Duplicate or unsupported response adjudication")
        values[key] = row
    return values


def load_rows(result, cases, model, partial=False):
    directory = result / "runs" / model
    if not (directory / "behavior.jsonl").exists():
        if partial:
            return []
        raise ValueError("Missing model responses: " + model)
    raw = (directory / "behavior.jsonl").read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("Uncommitted raw response suffix")
    rows = [json.loads(line) for line in raw.splitlines()]
    receipt = json.loads((directory / "run_receipt.json").read_text())
    plan = json.loads((result / "frozen_plan.json").read_text())
    if (receipt["model_id"], receipt["model_revision"]) != (
        plan["models"][model]["model_id"],
        plan["models"][model]["revision"],
    ):
        raise ValueError("The model identity differs from the frozen plan")
    if (
        receipt["worker_sha256"] != plan["worker_sha256"]
        or receipt["dataset_sha256"] != sha(DATA.read_bytes())
        or receipt["scorer_sha256"] != sha(Path(scorer.__file__).read_bytes())
    ):
        raise ValueError("Frozen source/data/scorer identity differs")
    if not partial:
        complete = json.loads((directory / "completion.json").read_text())
        if len(rows) != 1440 or complete["behavior_sha256"] != sha(raw):
            raise ValueError("Incomplete or changed completed model run")
    if len({x["case_id"] for x in rows}) != len(rows):
        raise ValueError("Duplicate model response")
    for row in rows:
        case = cases[row["case_id"]]
        if row["model_key"] != model or any(
            row[field] != case[field] for field in ("family", "condition", "scenario_id")
        ):
            raise ValueError("Response metadata does not match its actual item")
        if row["prompt"]["messages"][1] != {"role": "user", "content": case["question"]}:
            raise ValueError("Changed raw question")
        if len(row["prompt"]["messages"]) != 2 or row["prompt"]["enable_thinking"] is not False:
            raise ValueError("Responses must be independent native-OFF chats")
        if row["status"] != "ok":
            raise ValueError("Inference errors must be resolved explicitly")
        if scorer.grade_response(case, row["score_text"]) != row["source_grade"]:
            raise ValueError("Independent source regrading differs")
        if len(row["generated_ids"]) != row["generated_tokens"] or row["generated_tokens"] > 64:
            raise ValueError("Generation budget metadata differs")
    return rows


def reviewed_rows(raw_rows, cases, overrides):
    result = []
    for row in raw_rows:
        case = cases[row["case_id"]]
        review = semantic.review(case, row)
        override = overrides.get((row["model_key"], row["case_id"]))
        if override:
            if row["outcome"] != "manual_review" or row["truncated"]:
                raise ValueError(
                    "Individual review may not rewrite completed automatic grades or caps"
                )
            if sha(row["score_text"].encode()) != override["response_sha256"]:
                raise ValueError("Individual review does not match the preserved response")
            review = review | {
                "outcome": override["final_outcome"],
                "possible_outcomes": [override["final_outcome"]],
                "reason": "individual_context_review: " + override["reason"],
            }
        result.append(row | {"review": review})
    return result


def counts(rows):
    outcomes = Counter(x["review"]["outcome"] for x in rows)
    correct_min = outcomes["correct"]
    correct_max = sum("correct" in x["review"]["possible_outcomes"] for x in rows)
    return {
        "n_inputs": len(rows),
        "outcomes": dict(outcomes),
        "source_outcomes": dict(Counter(x["outcome"] for x in rows)),
        "correct_min": correct_min,
        "correct_max": correct_max,
        "accuracy_min": correct_min / len(rows) if rows else None,
        "accuracy_max": correct_max / len(rows) if rows else None,
        "review_ambiguous": outcomes["manual_review"],
        "model_generated_tokens": sum(x["generated_tokens"] for x in rows),
        "generation_seconds": sum(x["elapsed_seconds"] for x in rows),
    }


def situation_metrics(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["scenario_id"]][row["condition"]] = row
    result = []
    for world, group in grouped.items():
        if set(group) != set(CONDITIONS):
            continue
        outcomes = {key: row["review"]["outcome"] for key, row in group.items()}
        possible = {key: set(row["review"]["possible_outcomes"]) for key, row in group.items()}
        exact_pair = outcomes["trap"] == "lure" and outcomes["clean"] == "correct"
        possible_pair = "lure" in possible["trap"] and "correct" in possible["clean"]
        controls = ("clean", "counterfactual", "counterfactual_clean")
        result.append(
            {
                "scenario_id": world,
                "family": group["trap"]["family"],
                "analysis_split": group["trap"]["analysis_split"],
                "trap_outcome": outcomes["trap"],
                "clean_outcome": outcomes["clean"],
                "counterfactual_outcome": outcomes["counterfactual"],
                "counterfactual_clean_outcome": outcomes["counterfactual_clean"],
                "lure_clean_pair": exact_pair,
                "lure_clean_pair_possible": possible_pair,
                "all_other_conditions_correct": all(outcomes[c] == "correct" for c in controls),
                "strict_signature": exact_pair and all(outcomes[c] == "correct" for c in controls),
                "strict_signature_possible": possible_pair
                and all("correct" in possible[c] for c in controls),
                "any_wrong_trap_clean_correct": outcomes["trap"] in {"lure", "other_incorrect"}
                and outcomes["clean"] == "correct",
            }
        )
    return result


def summarize_worlds(worlds):
    return {
        "n_base_situations": len(worlds),
        "lure_clean_pair_min": sum(x["lure_clean_pair"] for x in worlds),
        "lure_clean_pair_max": sum(x["lure_clean_pair_possible"] for x in worlds),
        "strict_signature_min": sum(x["strict_signature"] for x in worlds),
        "strict_signature_max": sum(x["strict_signature_possible"] for x in worlds),
        "all_other_conditions_correct": sum(x["all_other_conditions_correct"] for x in worlds),
        "any_wrong_trap_clean_correct": sum(x["any_wrong_trap_clean_correct"] for x in worlds),
    }


def render_html(models, cases, summary):
    e = html.escape
    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>CT-OR 2B / 9B OFF</title><style>",
        "body{font:16px/1.5 system-ui;max-width:1200px;margin:30px auto;padding:0 16px}",
        "table{border-collapse:collapse;width:100%;margin:12px 0}"
        "td,th{border:1px solid #ddd;padding:9px}",
        "pre{white-space:pre-wrap;font:inherit;background:#f6f7fa;padding:12px}",
        "details{border:1px solid #ddd;border-radius:7px;margin:10px 0;padding:10px}",
        "summary{cursor:pointer;font-weight:600}.correct{color:#08753c}.lure{color:#ae2222}",
        "</style><h1>CT-OR v2-30 · 2B / 9B · OFF</h1>",
        "<p>360개 기본 상황, 모델당 1,440입력. 같은 L4·BF16·greedy·64토큰. "
        "검토 후에도 모호한 답은 남기며 구간은 신뢰구간이 아니라 채점 불확실성 범위다.</p>",
        "<table><tr><th>모델</th><th>확정 정답</th><th>가능 정답 상한</th>"
        "<th>검토 모호</th><th>함정답·대조정답 쌍</th></tr>",
    ]
    for key in ("2b", "9b"):
        item = summary["models"][key]
        parts.append(
            f"<tr><td>{e(key)}</td><td>{item['correct_min']}/1440</td>"
            f"<td>{item['correct_max']}/1440</td><td>{item['review_ambiguous']}</td>"
            f"<td>{item['situations']['lure_clean_pair_min']}–"
            f"{item['situations']['lure_clean_pair_max']}/360</td></tr>"
        )
    parts.append("</table>")
    indexed = {key: {x["case_id"]: x for x in rows} for key, rows in models.items()}
    for family in dict.fromkeys(x["family"] for x in cases.values()):
        family_cases = [x for x in cases.values() if x["family"] == family]
        parts.append(f"<details><summary>{e(family)} · 30 situations</summary>")
        for world in dict.fromkeys(x["scenario_id"] for x in family_cases):
            quartet = [x for x in family_cases if x["scenario_id"] == world]
            parts.append(f"<details><summary>{e(world)}</summary>")
            for case in quartet:
                parts.append(
                    f"<h4>{e(case['condition'])}</h4><pre>{e(case['question'])}</pre>"
                    f"<p>Gold: {e(case['answer_spec']['gold']['canonical'])} · "
                    f"Lure: {e(case['answer_spec']['lure']['canonical'])}</p><table>"
                    "<tr><th>모델</th><th>실제 응답</th><th>원채점 → 검토</th></tr>"
                )
                for key in ("2b", "9b"):
                    row = indexed[key][case["case_id"]]
                    parts.append(
                        f"<tr><td>{key}</td><td>{e(row['score_text'])}</td>"
                        f"<td>{e(row['outcome'])} → "
                        f"<span class='{e(row['review']['outcome'])}'>"
                        f"{e(row['review']['outcome'])}</span><br>"
                        f"{e(row['review']['reason'])}</td></tr>"
                    )
                parts.append("</table>")
            parts.append("</details>")
        parts.append("</details>")
    return "".join(parts) + "</html>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review-queue-only", action="store_true")
    args = parser.parse_args()
    output = args.output or args.result / "report"
    output.mkdir(parents=True, exist_ok=True)
    cases = {x["case_id"]: x for x in json.loads(DATA.read_text(encoding="utf-8"))["cases"]}
    overrides = read_overrides(args.result)
    models = {
        key: reviewed_rows(
            load_rows(args.result, cases, key, args.review_queue_only), cases, overrides
        )
        for key in ("2b", "9b")
    }
    review_queue = []
    for key, rows in models.items():
        for row in rows:
            if row["review"]["outcome"] != "manual_review":
                continue
            case = cases[row["case_id"]]
            review_queue.append(
                {
                    "model_key": key,
                    "case_id": row["case_id"],
                    "family": row["family"],
                    "condition": row["condition"],
                    "question": case["question"],
                    "response": row["score_text"],
                    "response_sha256": sha(row["score_text"].encode()),
                    "gold": case["answer_spec"]["gold"]["canonical"],
                    "lure": case["answer_spec"]["lure"]["canonical"],
                    "reason": row["review"]["reason"],
                    "possible_outcomes": ",".join(row["review"]["possible_outcomes"]),
                }
            )
    csv_file(output / "remaining_review.csv", review_queue)
    if args.review_queue_only:
        print(
            json.dumps(
                {
                    "status": "partial_review_export",
                    "models": {k: len(v) for k, v in models.items()},
                    "n_remaining_review": len(review_queue),
                }
            )
        )
        return 0
    receipts = {
        key: json.loads((args.result / "runs" / key / "model_receipt.json").read_text())
        for key in models
    }
    for field in ("gpu", "gpu_memory_bytes", "model_dtype", "packages", "attn_implementation"):
        if receipts["2b"][field] != receipts["9b"][field]:
            raise ValueError("Model comparison differs in execution setting: " + field)
    worlds = {key: situation_metrics(rows) for key, rows in models.items()}
    summary = {
        "status": "complete",
        "n_base_situations": 360,
        "n_inputs_per_model": 1440,
        "n_total_responses": 2880,
        "language": "en",
        "mode": "off",
        "models": {
            key: counts(rows) | {"situations": summarize_worlds(worlds[key])}
            for key, rows in models.items()
        },
        "grading": {
            "source_scorer_sha256": sha(Path(scorer.__file__).read_bytes()),
            "semantic_protocol": semantic.PROTOCOL,
            "semantic_source_sha256": sha(Path(semantic.__file__).read_bytes()),
            "individual_adjudications": len(overrides),
            "uncertainty_bounds": (
                "Possible readings of unresolved answers, not confidence intervals."
            ),
        },
        "scope": "Descriptive behavior on authored bilingual/condition variants; no SAE or ON.",
    }
    flat, family_rows, world_rows = [], [], []
    for key, rows in models.items():
        for row in rows:
            case = cases[row["case_id"]]
            flat.append(
                {
                    "model_key": key,
                    "case_id": row["case_id"],
                    "scenario_id": row["scenario_id"],
                    "family": row["family"],
                    "condition": row["condition"],
                    "analysis_split": row["analysis_split"],
                    "response": row["score_text"],
                    "source_outcome": row["outcome"],
                    "reviewed_outcome": row["review"]["outcome"],
                    "review_reason": row["review"]["reason"],
                    "possible_outcomes": ",".join(row["review"]["possible_outcomes"]),
                    "gold": case["answer_spec"]["gold"]["canonical"],
                    "lure": case["answer_spec"]["lure"]["canonical"],
                    "generated_tokens": row["generated_tokens"],
                }
            )
        world_rows.extend({"model_key": key, **world} for world in worlds[key])
        for family in dict.fromkeys(x["family"] for x in rows):
            subset = [x for x in rows if x["family"] == family]
            stats = counts(subset)
            pair = summarize_worlds([w for w in worlds[key] if w["family"] == family])
            family_rows.append(
                {
                    "model_key": key,
                    "family": family,
                    "correct_min": stats["correct_min"],
                    "correct_max": stats["correct_max"],
                    "n_inputs": 120,
                    "remaining_review": stats["review_ambiguous"],
                    **pair,
                }
            )
    csv_file(output / "responses.csv", flat)
    csv_file(output / "families.csv", family_rows)
    csv_file(output / "situations.csv", world_rows)
    by_condition = {
        key: {
            condition: counts([x for x in rows if x["condition"] == condition])
            for condition in CONDITIONS
        }
        for key, rows in models.items()
    }
    json_file(output / "by_condition.json", by_condition)
    by_split = {
        key: {
            split: counts([x for x in rows if x["analysis_split"] == split])
            for split in dict.fromkeys(x["analysis_split"] for x in rows)
        }
        for key, rows in models.items()
    }
    json_file(output / "by_analysis_split.json", by_split)
    indexed = {key: {x["case_id"]: x for x in rows} for key, rows in models.items()}
    identical = sum(
        indexed["2b"][case_id]["prompt"]["input_ids"]
        == indexed["9b"][case_id]["prompt"]["input_ids"]
        and indexed["2b"][case_id]["prompt"]["text"] == indexed["9b"][case_id]["prompt"]["text"]
        for case_id in cases
    )
    summary["identical_prompt_text_and_ids"] = identical
    transitions = Counter(
        (indexed["2b"][case_id]["review"]["outcome"], indexed["9b"][case_id]["review"]["outcome"])
        for case_id in cases
    )
    json_file(
        output / "paired_transitions.json",
        [{"2b": a, "9b": b, "n_inputs": n} for (a, b), n in transitions.items()],
    )
    json_file(output / "summary.json", summary)
    lines = [
        "# CT-OR v2-30 · 2B/9B OFF",
        "",
        "전체 영어 360상황·모델당1,440입력의 실제 응답 비교다.",
        "같은 L4·BF16·SDPA·greedy·64토큰이며 한 요청에 한 문제를 독립적으로 입력했다.",
        "",
        "| 모델 | 확정 정답/1,440 | 모호한 해석을 포함한 정답 상한 | "
        "잔여 모호 | 함정답+대조정답/360 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, item in summary["models"].items():
        lines.append(
            f"| {key} | {item['correct_min']} ({item['accuracy_min']:.1%}) | "
            f"{item['correct_max']} ({item['accuracy_max']:.1%}) | {item['review_ambiguous']} | "
            f"{item['situations']['lure_clean_pair_min']}–"
            f"{item['situations']['lure_clean_pair_max']} |"
        )
    lines += [
        "",
        "범위는 신뢰구간이 아니라 답의 해석 불확실성이다. 원채점은 보존했고, "
        "두 모델에 동일한 의미 검토 규칙과 개별 응답 기록을 적용했다.",
        "특히 논리 문항의 bare False는 명제 거짓과 비함의 판단이 모호해 "
        "정답으로 임의 환산하지 않는다.",
        "",
        "| 유형 | 2B 확정–가능정답/120 | 9B 확정–가능정답/120 | 2B 함정쌍/30 | 9B 함정쌍/30 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for family in dict.fromkeys(x["family"] for x in cases.values()):
        a, b = [
            next(x for x in family_rows if x["model_key"] == key and x["family"] == family)
            for key in ("2b", "9b")
        ]
        lines.append(
            f"| {family} | {a['correct_min']}–{a['correct_max']} | "
            f"{b['correct_min']}–{b['correct_max']} | "
            f"{a['lure_clean_pair_min']}–{a['lure_clean_pair_max']} | "
            f"{b['lure_clean_pair_min']}–{b['lure_clean_pair_max']} |"
        )
    lines += [
        "",
        "situations.csv는 네 조건의 확정/가능 signature를 함께 보존한다. "
        "조건·번역·토큰을 독립 상황 수로 늘리지 않았다.",
        "이번 비교는 이 데이터와 OFF64 정책의 결과이며 모델의 최대 능력이나 "
        "크기만의 인과 효과가 아니다.",
        "전층 SAE/ON 실험은 수행하지 않았다.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "report.html").write_text(render_html(models, cases, summary), encoding="utf-8")
    print(json.dumps({"status": "complete", "models": summary["models"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

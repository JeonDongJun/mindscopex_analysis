"""Extract exact shared situations without changing prior transfer data or grades."""

from __future__ import annotations

import csv
import hashlib
import html
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/cognitive_traps_four_model_transfer_20261103"
OUTPUT = ROOT / "results/cognitive_traps_four_model_overlap_20261103"
MODELS = ("2b", "9b", "27b", "35ba3b")
ROLES = ("source_control", "matched_control", "candidate", "wrapper_replication")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flags(group):
    def check(role, outcome, upper=False):
        row = group[role]
        if upper and row["outcome"] == "manual_review":
            return outcome in row["possible_outcomes"].split(",")
        return row["outcome"] == outcome

    source = check("source_control", "correct")
    matched = source and check("matched_control", "correct")
    candidate = check("candidate", "lure")
    return {
        "strict_signature": matched and candidate and check("wrapper_replication", "lure"),
        "rewritten_both_controls_pair": matched and candidate,
        "rewritten_source_pair": source and candidate,
        "same_lure_without_control_requirement": candidate,
        "possible_strict_signature": all(check(r, "correct", True) for r in ROLES[:2])
        and all(check(r, "lure", True) for r in ROLES[2:]),
    }


def main():
    flat = read_csv(BASE / "report/responses.csv")
    world_rows = read_csv(BASE / "report/worlds.csv")
    groups = {key: defaultdict(dict) for key in MODELS}
    for row in flat:
        groups[row["model_key"]][row["scenario_id"]][row["role"]] = row
    family = {r["scenario_id"]: r["family"] for r in world_rows}
    assert len(flat) == 3848 and len(family) == 175
    verified = {}
    for row in world_rows:
        key, world = row["model_key"], row["scenario_id"]
        derived = flags(groups[key][world])
        for metric, value in derived.items():
            if metric != "same_lure_without_control_requirement":
                assert row[metric] == str(value)
        verified[key, world] = derived
    results = {}
    for metric in next(iter(verified.values())):
        selected = {key: {w for w in family if verified[key, w][metric]} for key in MODELS}
        overlaps = []
        for size in (2, 3, 4):
            for combination in itertools.combinations(MODELS, size):
                shared = sorted(set.intersection(*(selected[k] for k in combination)))
                overlaps.append(
                    {
                        "models": list(combination),
                        "n_situations": len(shared),
                        "families": dict(sorted(Counter(family[w] for w in shared).items())),
                        "worlds": shared,
                    }
                )
        results[metric] = overlaps

    def lookup(metric, model_group):
        return next(r for r in results[metric] if r["models"] == list(model_group))

    core = lookup("strict_signature", MODELS[1:])
    raw = lookup("same_lure_without_control_requirement", MODELS)
    confirmed_larger = {
        world: [key for key in MODELS[1:] if verified[key, world]["strict_signature"]]
        for world in family
    }
    pool_worlds = sorted(w for w, keys in confirmed_larger.items() if len(keys) >= 2)
    pool = {
        "models": list(MODELS[1:]),
        "minimum_confirmed_models": 2,
        "n_situations": len(pool_worlds),
        "worlds": pool_worlds,
        "families": dict(sorted(Counter(family[w] for w in pool_worlds).items())),
    }
    assert core["worlds"] == ["ct1101_belief_bias_01", "ctor2_belief_bias_16"]
    assert lookup("strict_signature", MODELS)["n_situations"] == 0
    assert raw["n_situations"] == 14
    assert pool["families"] == {"belief_bias": 7, "false_premise": 4}
    raw_controls = {
        key: {
            role: dict(Counter(groups[key][w][role]["outcome"] for w in raw["worlds"]))
            for role in ROLES
        }
        for key in MODELS
    }
    assert raw_controls["2b"]["source_control"] == {"lure": 14}
    dataset_path = ROOT / "experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json"
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))["cases"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "complete",
        "n_base_situations": 175,
        "new_model_generations": 0,
        "strict_definition": (
            "Each model: both controls correct, candidate/wrapper designated lure."
        ),
        "same_lure_definition": "Only the candidate designated lure; controls not required.",
        "intersections": results,
        "at_least_two_larger_models": pool,
        "all_four_same_lure_control_outcomes": raw_controls,
        "source_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (BASE / "report/responses.csv", BASE / "report/worlds.csv", dataset_path)
        },
        "scope": "Post-evaluation overlap extraction from the fixed9B-selected discovery panel.",
    }
    write_json(OUTPUT / "summary.json", summary)
    for name, selection, purpose in (
        ("shared_9b_27b_35b", core, "Confirmed shared controlled errors in9B/27B/35B-A3B."),
        (
            "shared_at_least_two_larger",
            pool,
            "Confirmed in at least two larger models; inspect confirmed_larger_models per world.",
        ),
        ("same_lure_all_four", raw, "Shared wrong answers only; not confirmed controlled traps."),
    ):
        chosen = [
            c
            for c in cases
            if c["source_scenario_id"] in selection["worlds"] and c["rewrite_role"] in ROLES
        ]
        exported = []
        for case in chosen:
            world, role = case["source_scenario_id"], case["rewrite_role"]
            exported.append(
                case
                | {
                    "evaluation_status": "completed_four_model_overlap_analysis",
                    "confirmed_larger_models": confirmed_larger[world],
                    "observed_responses": {
                        key: {
                            "response": groups[key][world][role]["response"],
                            "outcome": groups[key][world][role]["outcome"],
                        }
                        for key in MODELS
                    },
                }
            )
        write_json(
            OUTPUT / (name + ".json"),
            {
                "purpose": purpose,
                "n_situations": selection["n_situations"],
                "n_inputs": len(exported),
                "models_in_selection": selection["models"],
                "minimum_confirmed_models": selection.get("minimum_confirmed_models"),
                "cases": exported,
            },
        )
    rows = [
        {
            "models": "+".join(r["models"]),
            "n_situations": r["n_situations"],
            "families": json.dumps(r["families"], ensure_ascii=False),
            "worlds": ",".join(r["worlds"]),
        }
        for r in results["strict_signature"]
    ]
    write_csv(OUTPUT / "confirmed_intersections.csv", rows)
    lines = [
        "# 공통 함정 상황",
        "",
        "기존 결과만 재집계했으며 새 모델 생성은 없다.",
        "",
        "네 모델 모두의 확정 공통 상황은0개다. 9B·27B·35B 공통은2개이며 모두 belief_bias다.",
        "9B·27B·35B 중 두 모델 이상에서 확정된 상황은11개: belief_bias7개, false_premise4개다.",
        "",
        "| 모델 조합 | 확정 공통 상황 | 유형 |",
        "| --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(f"| {row['models']} | {row['n_situations']} | {row['families']} |")
    lines += [
        "",
        "네 모델 모두 candidate에서 같은 지정 함정답을 낸 상황은14개다.",
        "conditional_direction10개, belief_bias2개, false_premise2개다.",
        "그러나 2B는 그 14개 모두 원래 대조군에서도 함정답을 냈다. "
        "표현 변화로 인한 오류로 확정하지 않는다.",
        "",
        "9B·27B·35B 공통2상황:",
        *["- " + w for w in core["worlds"]],
        "",
        "둘 다 A⊆B, C⊆B에서 C⊆A를 단정한다. 정답은 판단 불가다.",
        "belief_bias는 데이터셋의 유형명이며, 특정 심리적/내부 기제를 검증한 결과는 아니다.",
        "첫 상황에서 2B는 네 역할 모두 False로 답해 판정 유보, "
        "둘째는 대조군부터 Valid로 오답이었다.",
        "모호한 답을 가능한 성공으로 포함한 교집합은 summary.json에서 별도로 보존한다.",
        "이번 교집합은 질문 위치 변화까지 요구하지 않는다. "
        "별도 위치 검증 결과는 원래 transfer 보고서를 참조한다.",
        "",
    ]
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    e = html.escape
    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>공통 함정 상황</title><style>body{max-width:1100px;margin:30px auto;",
        "padding:0 16px;font:16px/1.6 system-ui}table{border-collapse:collapse;width:100%}",
        "th,td{border:1px solid #ccc;padding:8px}details{padding:12px;border:1px solid #ddd;",
        "margin:12px 0}pre{white-space:pre-wrap;font:inherit}summary{cursor:pointer}</style>",
        "<h1>공통 함정 상황</h1><p>대조군 둘 다 정답 + 후보/중립 문구 모두 함정답: ",
        "네 모델 공통0개, 9B·27B·35B 공통2개. 두 상황은 모두 범주 관계 오류다.</p>",
        "<p>candidate 함정답만 보면 네 모델 공통14개지만,2B는 대조군도14개 전부 함정답이었다.</p>",
    ]
    for filename in ("shared_9b_27b_35b", "shared_at_least_two_larger", "same_lure_all_four"):
        panel = json.loads((OUTPUT / (filename + ".json")).read_text())
        parts.append(f"<h2>{e(filename)} · {panel['n_situations']}상황</h2>")
        for world in dict.fromkeys(c["source_scenario_id"] for c in panel["cases"]):
            parts.append(f"<details><summary>{e(world)} · {e(family[world])}</summary>")
            for case in panel["cases"]:
                if case["source_scenario_id"] != world:
                    continue
                parts.append(
                    f"<details><summary>{e(case['rewrite_role'])}</summary>"
                    f"<pre>{e(case['question'])}</pre><p>정답: "
                    f"{e(case['answer_spec']['gold']['canonical'])}</p><table>"
                )
                for key, response in case["observed_responses"].items():
                    parts.append(
                        f"<tr><th>{e(key)}</th><td>{e(response['response'])}</td>"
                        f"<td>{e(response['outcome'])}</td></tr>"
                    )
                parts.append("</table></details>")
            parts.append("</details>")
    (OUTPUT / "report.html").write_text("".join(parts) + "</html>\n", encoding="utf-8")
    write_json(
        OUTPUT / "validation.json",
        {
            "status": "PASS",
            "base_worlds": 175,
            "source_responses": 3848,
            "definitions_recounted_from_responses": True,
            "prior_world_flags_match": True,
            "confirmed_all_four": 0,
            "confirmed_three_larger": 2,
            "confirmed_at_least_two_larger": 11,
            "all_four_candidate_lure": 14,
            "2b_original_control_lure_in_these": 14,
            "new_generations": 0,
        },
    )
    print(
        json.dumps(
            {
                "confirmed_three_larger": core,
                "all_four_same_lure": raw,
                "output": OUTPUT.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

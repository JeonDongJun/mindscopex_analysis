"""Explain only existing FULL-audited paired residual diagnostics; never run models."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = "results/analysis/presentation/2026-10-07/whole_clean_patch"
STATUS = "verified_FULL_native_whole_clean_last_token_patch"
AUDITOR_PATH = "scripts/prepare_targeted_whole_clean_residual_patch_20261007.py"
AUDITOR_SHA = "7ab897e1faa19e85051807842b78698eb0f8338ea3e002a81846445158459aeb"
DRIVER_PATH = "experiments/jobs/targeted_whole_clean_residual_patch.py"
DRIVER_SHA = "f76073a2125ef504413c327d582a84fd3f52a0c545d9a415ac4b6853d2338519"
ARMS = ("baseline", "identity", "opposite_pair_state", "RD_19101", "RD_19102", "RD_19103")
LAYERS = (47, 55, 63)
LIMIT = (
    "한 발견용(DISC) 함정·대조 쌍의 내부 상태 진단. 마지막 입력 토큰의 한 층만 교환. "
    "이전 토큰과 캐시·전체 풀이 과정은 옮기지 않음. 대조의 상태가 필요한 진단이며 "
    "새 문제에 곧바로 쓰는 스티어링이나 함정 특징 발견의 증거가 아님. "
    "63층은 마지막 층의 직접 출력 대조. 교정돼도 앞선 회로나 특징을 찾았다는 뜻이 아님. "
    "실패해도 다른 토큰·층·SAE 개입이 불가능하다는 결론은 아님. "
    "세 층과 세 무작위 방향은 독립 문항·반복으로 세지 않음."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def typed_equal(a, b):
    return encoded(a) == encoded(b)


def presentation_data(proof, asset, rows, attempts):
    if proof.get("status") != STATUS or any(proof.get(key) is not True for key in (
        "technical_completed", "causal_protocol_gate", "identity_passed", "source_replay_passed",
        "source_weight_identity_passed", "restoration_passed", "FULL_all_member_hashes_verified",
    )):
        raise ValueError("Existing_strict_FULL_scientific_audit_required")
    layer = proof.get("layer_zero_based")
    if type(layer) is not int or layer not in LAYERS or asset["layer_zero_based"] != layer:
        raise ValueError("Own_layer47_55_63_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    if (len(cases) != 2 or {c["condition"] for c in cases.values()} != {"trap", "clean"}
            or any(c["split"] != "discovery" for c in cases.values())):
        raise ValueError("One_actual_DISC_trap_clean_pair_required")
    expected = {(cid, arm) for cid in cases for arm in ARMS}
    planned = [(a["case_id"], a["arm"]) for a in attempts]
    available = {(a["case_id"], a["arm"]) for a in attempts if a["status"] == "completed"}
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    if (len(planned) != 12 or len(set(planned)) != 12 or set(planned) != expected
            or any(a["status"] not in {"completed", "unavailable"} for a in attempts)
            or len(lookup) != len(rows) or set(lookup) != available
            or any(type(r.get("generation_calls")) is not int or r["generation_calls"] != 1
                   for r in rows)):
        raise ValueError("12_planned_slots_actual_calls_and_unavailable_denominators_required")
    if any((cid, arm) not in available for cid in cases
           for arm in ("baseline", "identity", "opposite_pair_state")):
        raise ValueError("Actual_baseline_identity_and_donor_for_both_inputs_required")
    if not typed_equal(proof.get("counts"), {
        "cases": 2, "baselines": 2, "interventions": len(rows) - 2,
        "planned_conditions": 12, "unavailable": 12 - len(rows),
    }):
        raise ValueError("Exact_FULL_counts_required")
    result = []
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        case, row = cases[cid], lookup.get((cid, arm))
        baseline = lookup[cid, "baseline"]
        result.append({
            "case_id": cid, "condition": case["condition"], "arm": arm,
            "status": attempt["status"], "correct_answer": case["correct_answer"],
            "baseline_answer": baseline["answer"], "baseline_label": baseline["answer_label"],
            "after_answer": row["answer"] if row else None,
            "after_label": row["answer_label"] if row else "unavailable",
            "raw_text_verbatim": row["raw_text"] if row else None,
            "valid_complete_answer": row["valid_complete_answer"] if row else None,
            "hit_max_tokens": row["hit_max_tokens"] if row else None,
            "actual_generation_calls": row["generation_calls"] if row else 0,
            "actual_edit_l2": row["actual_edit_l2"] if row else None,
            "h0_sha256": row["h0_sha256"] if row else None,
            "applied_post_sha256": row["observed_post_sha256"] if row else None,
            "donor_case_id": asset["donor_case_ids"][cid] if arm == "opposite_pair_state" else None,
        })
    return {
        "schema_version": 1, "kind": "whole_clean_last_prompt_token_diagnostic",
        "run_name": proof["run_name"], "source_run_directory": proof["run_directory"],
        "source_archive_sha256": proof["archive_sha256"], "layer_zero_based": layer,
        "layer_role": proof["layer_role"], "alpha": 1.0,
        "unique_inputs": 2, "semantic_families": 1, "planned_conditions": 12,
        "actual_native_generations": len(rows), "unavailable_conditions": 12 - len(rows),
        "new_model_generation_calls": 0, "SAE_loaded": False,
        "deployable_steering_established": False, "independent_final_validation": False,
        "maximum_layer_influence_established": False, "existing_scientific_proof": proof,
        "source_code_sha256": asset["source_code_sha256"],
        "examples": [{"case_id": c["case_id"], "condition": c["condition"],
                      "question_verbatim": c["question"], "prompt_verbatim": c["prompt"],
                      "correct_answer": c["correct_answer"]} for c in asset["cases"]],
        "conditions": result, "interpretation_limit": LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    if any(digest((root / p).read_bytes()) != sha
           for p, sha in ((AUDITOR_PATH, AUDITOR_SHA), (DRIVER_PATH, DRIVER_SHA))):
        raise ValueError("Frozen_original_patch_auditor_and_runner_required")
    from scripts import prepare_targeted_whole_clean_residual_patch_20261007 as auditor

    run = auditor.planner.repository_run(run_dir, root)
    proof = auditor.audit_run(run, root=root, plan=plan, state=state)
    names = ("original_cohort.json", "response_ledger.json", "attempt_ledger.json")
    values = []
    for name in names:
        raw = (run / "artifacts" / name).read_bytes()
        if digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Post_FULL_audit_member_changed")
        values.append(json.loads(raw))
    return presentation_data(proof, *values)


def landing(items):
    if len({i["layer_zero_based"] for i in items}) != len(items):
        raise ValueError("Do_not_repeat_the_same_layer_as_new_evidence")
    rows, cards, links = [], [], []
    for item in sorted(items, key=lambda value: value["layer_zero_based"]):
        layer = item["layer_zero_based"]
        layer_name = f"{layer}층" + (" · 직접 출력 대조" if layer == 63 else " · 중간 상태 진단")
        lookup = {(r["condition"], r["arm"]): r for r in item["conditions"]}
        for arm in ARMS[2:]:
            t, c = lookup["trap", arm], lookup["clean", arm]
            arm_name = "서로의 내부 상태" if arm == "opposite_pair_state" else "무작위 " + arm[3:]
            def answer(row):
                if row["status"] == "unavailable":
                    return "확보 불가"
                if row["hit_max_tokens"]:
                    return str(row["after_answer"]) + " · 길이 제한"
                if not row["valid_complete_answer"]:
                    return str(row["after_answer"]) + " · 출력 오류"
                return str(row["after_answer"])
            rows.append((layer_name, arm_name, f"{t['baseline_answer']} → {answer(t)}",
                         f"{c['baseline_answer']} → {answer(c)}"))
        links.append((item["export_name"], layer_name))
    if items:
        for example in items[0]["examples"]:
            cards.append(
                "<article><h3>" + ("함정 문항" if example["condition"] == "trap" else "대조 문항")
                + "</h3><p class='bubble'>" + html.escape(example["question_verbatim"])
                + "</p><p>정답 <strong>" + html.escape(example["correct_answer"])
                + "</strong></p></article>"
            )
    table = "".join("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in row) + "</tr>"
                    for row in rows)
    generated = sum(i["actual_native_generations"] for i in items)
    unavailable = sum(i["unavailable_conditions"] for i in items)
    document = (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>대조 문항의 내부 상태 교환</title><style>"
        "body{max-width:1100px;margin:36px auto;padding:0 20px;font-family:Malgun Gothic,Arial;"
        "color:#243042;background:#fafbfc;line-height:1.6}h1{font-size:28px}h2{font-size:22px}"
        "table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px;"
        "border-bottom:1px solid #e3e8ee;text-align:left}th{background:#edf2f7}"
        ".cases{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}"
        "article{background:white;padding:16px;border:1px solid #e3e8ee;border-radius:12px}"
        ".bubble{padding:14px;background:#eff4fa;border-radius:14px;white-space:pre-wrap}"
        ".scroll{overflow-x:auto}small{color:#657184}a{color:#235c95}</style>"
        "<h1>대조 문항의 내부 상태 교환</h1><p>질문은 그대로. 마지막 입력 토큰의 한 층에서 "
        "함정은 대조의 상태, 대조는 함정의 상태를 받음. 추론 출력 없이 실제 답 비교.</p>"
        f"<p><strong>{len(items)}/3층 FULL 검증 완료 · 실제 생성 {generated}조건 · "
        f"확보 불가 {unavailable}조건</strong></p><h2>교환 전 → 후의 답</h2>"
        "<div class='scroll'><table><thead><tr><th>층</th><th>조건</th>"
        "<th>함정 답 · 정답 7</th><th>대조 답 · 정답 7</th></tr></thead><tbody>"
        + table + "</tbody></table></div><p>층마다 원문 2개 × 6조건 = 계획 12조건. "
        "기본 답·그대로 넣기·상태 교환·무작위3방향. 확보 불가와 출력 오류도 분모에 유지.</p>"
        "<h2>같은 사실 · 다른 문장 순서</h2><div class='cases'>" + "".join(cards)
        + "</div><h2>해석할 때 주의</h2><p>대조의 상태가 필요하므로 실행 가능한 스티어링과 "
        "구분하는 진단. 63층은 마지막 층의 직접 출력 대조이며, 교정돼도 앞선 함정 특징이나 "
        "회로를 찾았다는 뜻은 아님.</p><p>마지막 토큰의 한 층만 교환. 이전 토큰·캐시·전체 "
        "풀이를 옮기지 않으므로 실패해도 SAE 스티어링이 불가능하다고 결론낼 수 없음. "
        "한 DISC 쌍의 세 개 지점이며 독립 검증·전체 성능 개선이 아님.</p>"
        "<h2>검증된 원본 결과</h2><ul>"
        + "".join(f"<li><a href='{html.escape(p)}'>{html.escape(title)}</a></li>"
                  for p, title in links)
        + "</ul><p><a href='../report.html'>전체 결과로 돌아가기</a></p></html>"
    )
    readme = "\n".join([
        "# 대조 문항의 내부 상태 교환", "", "[표·원문 말풍선으로 보기](report.html)", "",
        f"{len(items)}/3층 FULL 검증 완료. 실제 생성 {generated}조건, 확보 불가 {unavailable}조건.",
        "층마다 원문2개 × 6조건 = 계획12조건. 기본·identity·교환·무작위3방향.", "",
        "| 층 | 조건 | 함정 답 전→후 (정답7) | 대조 답 전→후 (정답7) |",
        "| --- | --- | --- | --- |", *["| " + " | ".join(row) + " |" for row in rows], "",
        LIMIT, "", "기존 frozen helper의 strict FULL audit_run만 사용. 모델 생성·큐 변경0.",
        *[f"- [{title}]({name})" for name, title in links], "",
    ])
    return document, readme


def save_export(items, *, root=ROOT, output=OUTPUT):
    root = Path(root).resolve()
    destination = (root / output).resolve()
    if not destination.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_output_required")
    if len({item["layer_zero_based"] for item in items}) != len(items):
        raise ValueError("Do_not_repeat_the_same_layer_as_new_evidence")
    destination.mkdir(parents=True, exist_ok=True)
    rendered = []
    for item in items:
        raw = encoded(item)
        name = (f"whole_clean_patch_L{item['layer_zero_based']}_"
                f"{item['source_archive_sha256'][:12]}_{digest(raw)[:12]}.json")
        path = destination / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing_immutable_scientific_export_changed")
        if not path.exists():
            path.write_bytes(raw)
        rendered.append({**item, "export_name": name})
    document, readme = landing(rendered)
    (destination / "report.html").write_text(document, encoding="utf8")
    (destination / "README.md").write_text(readme, encoding="utf8")
    return [str(destination / "report.html"), str(destination / "README.md")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    items = [read_actual(run, plan=plan, state=state) for run in args.run]
    if not items:
        print(json.dumps({"status": "waiting_no_FULL_patch_runs", "model_generation_calls": 0}))
        return
    saved = save_export(items) if args.save else []
    print(json.dumps({"verified_layers": [i["layer_zero_based"] for i in items],
                      "actual_native_generations": sum(
                          i["actual_native_generations"] for i in items
                      ),
                      "new_model_generation_calls": 0, "saved_paths": saved}))


if __name__ == "__main__":
    main()

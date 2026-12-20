"""Fresh frozen FULL audit and concise presentation of fixed decode-only transfer."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = "results/analysis/presentation/2026-10-07/route_decode_transfer"
JOB = "targeted_route_temporal_transfer"
STATUS = "verified_FULL_posthoc_fixed_L55_K24_decode_only_transfer_diagnostic"
PINS = {
    "experiments/jobs/targeted_route_temporal_transfer.py":
        "3b6caf07212c658ab01747c3f819e5e18f4381d69e901a04215340c5215635da",
    "scripts/prepare_targeted_route_temporal_transfer_20261007.py":
        "d494c4f805d460d7015d4e5338ceec283bfc11c8b94ef5df9a18daadaf68580d",
}
ARMS = ("baseline", "identity", "decode_only:K24", "decode_only:RD_19101",
        "decode_only:RD_19102", "decode_only:RD_19103")
LIMIT = (
    "이미 관찰한 경로 문제 한 발견용 쌍에서 교정된 55층 K24·강도1.25를 고정. "
    "원 입력 마지막만 개입한 조건에서는13이 유지됐고, 생성 중 개입에서는10으로 바뀜. "
    "전이 결과로 특징·강도·층·문항을 다시 고르지 않음. 내부 보류24문항과 산술6문항은 "
    "서로 다른 분모로 표시. 같은 계열의 함정·대조·전제 변경은 독립 문제틀로 세지 않음. "
    "첫 출력 토큰은 유지하므로 첫 토큰부터 다른 오답에는 교정 범위가 제한됨. "
    "무작위3방향은 각자의 현재 생성 경로에서 가상 K24 수정량에 맞춘 대조이며 "
    "K24의 실제 전체 경로와 동일한 수정량을 보장하는 비교는 아님. "
    "기술 감사 통과와 성능 개선은 별개. 추론 출력 없는 숫자 답·잘림·출력 오류·"
    "정답 손상·비활성 문항 모두 유지. 새 독립 최종 벤치마크나 유형 공통 특징의 증거는 아님."
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def typed(left, right):
    return encoded(left) == encoded(right)


def numeric_display(raw):
    value = str(raw).strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if value.endswith(marker):
                value = value[:-len(marker)].strip()
                break
        else:
            return value or "빈 출력"


def presentation_data(proof, asset, rows, attempts, trajectories):
    gates = ("technical_completed", "causal_protocol_gate", "identity_passed",
             "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
             "FULL_all_member_hashes_verified")
    if (proof.get("status") != STATUS or proof.get("job") != JOB
            or any(proof.get(k) is not True for k in gates)
            or not typed(proof.get("layer"), 55) or not typed(asset.get("alpha"), 1.25)
            or asset.get("phases") != ["decode_only"]
            or asset.get("recipient_scope") not in {"normal_math", "whole_family_HELD_development"}
            or asset.get("recipient_outcomes_used_for_selection") is not False
            or asset["bank_authority"].get("source_original_transfer_flag") is not False
            or asset["bank_authority"].get("CF_HELD_math_used_for_selection") is not False):
        raise ValueError("Fresh_frozen_fixed_decode_only_FULL_scope_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    planned = [(c["case_id"], arm) for c in asset["cases"] for arm in ARMS]
    actual = [(r.get("case_id"), r.get("arm")) for r in rows]
    if (len(cases) != len(asset["cases"]) or not 0 < len(cases) <= 8
            or actual != planned
            or [(a.get("case_id"), a.get("arm")) for a in attempts] != planned
            or any(a.get("status") != "completed" for a in attempts)
            or any(not typed(r.get("generation_calls"), 1) for r in rows)
            or not typed(proof.get("n_planned_conditions"), len(planned))
            or not typed(proof.get("n_completed_generations"), len(planned))
            or not typed(proof.get("n_aliased_conditions"), 0)
            or not typed(proof.get("n_unavailable_conditions"), 0)
            or set(trajectories) != {r["condition_key"] for r in rows}):
        raise ValueError("All_actual_typed_fixed_six_arm_conditions_required")
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    records = []
    for row in rows:
        cid = row["case_id"]
        before, case = baselines[cid], cases[cid]
        correct_first = before.get("first_head_logits", {}).get("correct_first_token_id")
        generated = before.get("generated_token_ids")
        if (type(correct_first) is not int or correct_first < 0
                or not isinstance(generated, list)
                or any(type(token) is not int or token < 0 for token in generated)):
            raise ValueError("Actual_baseline_token_ID_and_correct_first_head_ID_required")
        before_first = generated[0] if generated else None
        if (type(row.get("valid_complete_answer")) is not bool
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("nonzero_edit_steps")) is not int
                or row["nonzero_edit_steps"] < 0
                or type(before.get("valid_complete_answer")) is not bool):
            raise ValueError("Typed_whole_answer_and_actual_activation_required")
        complete = row["valid_complete_answer"]
        before_correct = before["valid_complete_answer"] and before["answer_label"] == "correct"
        correct = complete and row["answer_label"] == "correct"
        steps = [e["control_geometry"] for e in trajectories[row["condition_key"]]
                 if e["control_geometry"].get("applied") is True]
        records.append({
            "case_id": cid, "pair_id": case["pair_id"], "primary_type": case["primary_type"],
            "semantic_group": case["semantic_group"], "condition": case["condition"],
            "split": case["split"], "arm": row["arm"], "correct_answer": case["correct_answer"],
            "designated_foil": case["lure_answer"], "before_answer": before["answer"],
            "before_label": before["answer_label"], "before_valid_complete":
                before["valid_complete_answer"], "after_answer": row["answer"],
            "after_label": row["answer_label"], "valid_complete_answer": complete,
            "hit_max_tokens": row["hit_max_tokens"], "raw_text_verbatim": row["raw_text"],
            "actual_generations": 1, "nonzero_edit_steps": row["nonzero_edit_steps"],
            "physical_noop": row["nonzero_edit_steps"] == 0,
            "active_wrong_complete_to_correct": bool(
                before["valid_complete_answer"] and before["answer_label"] in {"lure", "other"}
                and correct and row["nonzero_edit_steps"] > 0),
            "correct_preserved": bool(before_correct and correct),
            "correct_harmed": bool(before_correct and not correct),
            "RD_positive_norm_matched_steps": sum(
                g.get("available") is True and g.get("hypothetical_own_K24_actual_l2", 0) > 0
                for g in steps) if ":RD_" in row["arm"] else None,
            "RD_zero_target_steps": sum(g.get("hypothetical_own_K24_actual_l2") == 0
                                        for g in steps) if ":RD_" in row["arm"] else None,
            "first_generated_token_unchanged": True,
            "baseline_first_output_token_id": before_first,
            "correct_first_token_id": correct_first,
            "baseline_first_token_matches_correct": before_first == correct_first,
        })
    return {"schema_version": 1, "kind": "fixed_decode_only_development_transfer",
            "run_name": proof["run_name"], "recipient_scope": asset["recipient_scope"],
            "chunk_index": asset["chunk_index"], "archive_sha256": proof["archive_sha256"],
            "unique_inputs": len(cases), "planned_conditions": len(planned),
            "actual_generations": len(rows), "aliases": 0, "unavailable": 0,
            "semantic_groups": sorted({c["semantic_group"] for c in cases.values()}),
            "examples": [{"case_id": c["case_id"], "condition": c["condition"],
                          "question_verbatim": c["question"] if "question" in c else c["prompt"],
                          "correct_answer": c["correct_answer"]} for c in asset["cases"]],
            "conditions": records, "existing_scientific_proof": proof,
            "bank_authority": asset["bank_authority"], "new_model_generation_calls": 0,
            "independent_final_validation": False, "interpretation_limit": LIMIT}


def read_actual(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = Path(run_dir)
    run = run.resolve() if run.is_absolute() else (root / run).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Existing_repository_run_only")
    if any(sha((root / path).read_bytes()) != expected for path, expected in PINS.items()):
        raise ValueError("Frozen_executed_decode_transfer_driver_and_auditor_required")
    from scripts import prepare_targeted_route_temporal_transfer_20261007 as auditor

    proof = auditor.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    asset, rows, attempts, trajectories = (json.loads((run / "artifacts" / path).read_bytes())
        for path in ("original_cohort.json", "response_ledger.json", "attempt_ledger.json",
                     "trajectory_ledger.json"))
    item = presentation_data(proof, asset, rows, attempts, trajectories)
    item.update(source_run_directory=run.relative_to(root).as_posix(),
                authority_scope="fresh_frozen_transfer_audit_run_full_numerical_reaudit",
                current_code_sha256=PINS,
                source_zip_sha256=sha((run / "source.zip").read_bytes()),
                config_sha256=sha((run / "config.toml").read_bytes()),
                collection_receipt_sha256=sha((run / "collection_receipt.json").read_bytes()),
                scientific_proof_sha256=sha(encoded(proof)))
    return item


def endpoints(items):
    groups = {}
    for item in items:
        for row in item["conditions"]:
            if row["arm"] in {"baseline", "identity"}:
                continue
            key = item["recipient_scope"], row["primary_type"], row["arm"]
            groups.setdefault(key, []).append(row)
    result = []
    for (scope, primary, arm), rows in sorted(groups.items()):
        result.append({"scope": scope, "primary_type": primary, "arm": arm,
            "inputs": len(rows), "semantic_group_count": len({r["semantic_group"] for r in rows}),
            "before_correct": sum(r["before_valid_complete"] and r["before_label"] == "correct"
                                  for r in rows),
            "after_correct": sum(r["valid_complete_answer"] and r["after_label"] == "correct"
                                 for r in rows),
            "complete_wrong_opportunities": sum(r["before_valid_complete"]
                and r["before_label"] in {"lure", "other"} for r in rows),
            "active_rescues": sum(r["active_wrong_complete_to_correct"] for r in rows),
            "correct_harmed": sum(r["correct_harmed"] for r in rows),
            "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
            "physical_noop_inputs": sum(r["physical_noop"] for r in rows),
            "RD_positive_norm_matched_steps": sum(r["RD_positive_norm_matched_steps"] or 0
                                                  for r in rows)})
    return result


def prefix_endpoints(items):
    """Descriptive partition only; no bank, input or timing selection."""
    result = []
    for matching in (True, False):
        view = [{**item, "conditions": [row for row in item["conditions"]
                 if row["baseline_first_token_matches_correct"] is matching]} for item in items]
        result.extend({**row, "baseline_first_token_matches_correct": matching}
                      for row in endpoints(view))
    return result


def landing(items):
    keys = [(i["recipient_scope"], i["chunk_index"]) for i in items]
    case_ids = [r["case_id"] for i in items for r in i["conditions"] if r["arm"] == "baseline"]
    if len(keys) != len(set(keys)) or len(case_ids) != len(set(case_ids)):
        raise ValueError("A_completed_chunk_or_input_cannot_count_twice")
    planned = sum(i["planned_conditions"] for i in items)
    actual = sum(i["actual_generations"] for i in items)
    display = []
    for row in endpoints(items):
        display.append(("산술" if row["scope"] == "normal_math" else "내부 보류",
            row["primary_type"], row["arm"].replace("decode_only:", ""),
            f"{row['before_correct']} → {row['after_correct']} / {row['inputs']}",
            f"{row['active_rescues']} / {row['complete_wrong_opportunities']}",
            str(row["correct_harmed"]), str(row["invalid_or_truncated"]),
            str(row["physical_noop_inputs"]), str(row["RD_positive_norm_matched_steps"])))
    table = "".join("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>" for c in row)
                    + "</tr>" for row in display)
    prefix_display = [("산술" if row["scope"] == "normal_math" else "내부 보류",
        row["primary_type"], row["arm"].replace("decode_only:", ""),
        "일치" if row["baseline_first_token_matches_correct"] else "다름·없음",
        str(row["inputs"]), f"{row['active_rescues']} / {row['complete_wrong_opportunities']}",
        str(row["correct_harmed"]), str(row["invalid_or_truncated"]))
        for row in prefix_endpoints(items)]
    prefix_table = "".join("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>"
        for c in row) + "</tr>" for row in prefix_display)
    counterexamples = [row for item in items for row in item["conditions"]
        if row["arm"] == "decode_only:K24" and row["before_valid_complete"]
        and row["before_label"] in {"lure", "other"}
        and row["baseline_first_token_matches_correct"]
        and not (row["valid_complete_answer"] and row["after_label"] == "correct")]
    counterexample_table = "".join("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>"
        for c in (row["case_id"], row["condition"], row["correct_answer"],
                  numeric_display(row["before_answer"]), numeric_display(row["after_answer"]),
                  row["baseline_first_output_token_id"], row["correct_first_token_id"]))
        + "</tr>" for row in counterexamples)
    examples = []
    for item in items:
        lookup = {r["case_id"]: r for r in item["conditions"] if r["arm"] == "decode_only:K24"}
        for example in item["examples"][:2]:
            row = lookup[example["case_id"]]
            suffix = " · 잘림" if row["hit_max_tokens"] else (
                " · 출력 오류" if not row["valid_complete_answer"] else "")
            examples.append("<article><h3>" + html.escape(example["condition"]) + "</h3>"
                "<p class='bubble'>" + html.escape(example["question_verbatim"]) + "</p><p>정답 "
                + html.escape(example["correct_answer"]) + " · "
                + html.escape(numeric_display(row["before_answer"])) + " → "
                + html.escape(numeric_display(row["after_answer"]) + suffix) + "</p></article>")
    links = "".join("<li><a href='" + html.escape(i["export_name"]) + "'>"
                    + html.escape(i["run_name"]) + " · 원문·FULL·SHA</a></li>" for i in items)
    title = "고정 경로 특징 · 생성 중 개입의 다른 문항 전이"
    document = ("<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'><title>" + title
        + "</title><style>body{max-width:1200px;margin:32px auto;padding:0 20px;"
        "font-family:Malgun Gothic,Arial;line-height:1.6;background:#fafbfc;color:#263447}"
        "table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;"
        "text-align:left}th{background:#eaf0f7}.scroll{overflow:auto}.cases{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:white;"
        "border:1px solid #ddd;border-radius:12px;padding:16px}.bubble{white-space:pre-wrap;"
        "background:#eef4fa;border-radius:14px;padding:14px}</style><h1>" + title + "</h1>"
        f"<p><strong>완료 {len(items)}/4묶음 · {len(case_ids)}/30입력 · 계획 {planned}조건 · "
        f"실제 {actual}생성 · 동일 상태 재사용0 · 확보 불가0</strong></p>"
        "<p>대기·미완료 묶음은 분모 제외. 각 입력6조건: 원 답·무수정 확인·K24·무작위3방향.</p>"
        "<h2>정답 수·교정·손상</h2><div class='scroll'><table><thead><tr><th>자료</th>"
        "<th>유형</th><th>조건</th><th>정답 전→후 / 전체</th><th>교정 / 원 완결 오답</th>"
        "<th>원정답 손상</th><th>출력 오류·잘림</th><th>수정0 입력</th><th>RD 양수량 매칭 step</th>"
        "</tr></thead><tbody>" + table + "</tbody></table></div><p>오답 교정은 실제 활성 개입과 "
        "완결된 원 오답→정답만 집계. 단순 원정답 유지나 비활성 보존은 교정이 아님. "
        "RD step 수는 독립 문제나 반복 수가 아님.</p>"
        "<h2>첫 출력 토큰의 일치 여부</h2><p>실제 원 출력 token ID와 정답 후보의 실제 "
        "first_head_logits.correct_first_token_id를 비교. 문자 첫자리로 대체하지 않음. "
        "위 전체 분모를 그대로 나눈 진단이며 문항·은행·조건 선별에는 사용하지 않음.</p>"
        "<div class='scroll'><table><thead><tr><th>자료</th><th>유형</th><th>조건</th>"
        "<th>첫 token</th><th>전체</th><th>교정 / 원 완결 오답</th><th>정답 손상</th>"
        "<th>오류·잘림</th></tr></thead><tbody>" + prefix_table + "</tbody></table></div>"
        "<h3>첫 토큰을 맞혔는데도 고치지 못한 원 오답</h3><p>그대로 유지된 반례도 "
        "포함. 이 결과를 단순히 ‘첫 토큰부터 틀렸기 때문’으로 설명할 수 없음.</p>"
        "<div class='scroll'><table><thead><tr><th>문항</th><th>조건</th><th>정답</th>"
        "<th>원 답</th><th>K24 답</th><th>원 첫 ID</th><th>정답 첫 ID</th></tr></thead><tbody>"
        + counterexample_table + "</tbody></table></div><h2>문항 예시</h2><div class='cases'>"
        + "".join(examples) + "</div><p>각 완료 묶음의 고정 순서 첫2문항. 전체 원문·raw 응답은 "
        "JSON에 보존.</p><h2>해석 범위</h2><p>" + html.escape(LIMIT) + "</p><ul>" + links
        + "</ul><p><a href='../route_temporal/report.html'>원 경로 문제 · 입력/생성 시점 비교</a>"
        " · <a href='../report.html'>전체 결과</a></p></html>")
    readme = "\n".join(["# " + title, "", "[표·문항 말풍선](report.html)", "",
        f"완료 {len(items)}/4묶음, {len(case_ids)}/30입력, 계획{planned}/실제{actual}생성.",
        "미완료 제외. alias0/확보불가0은 완결 감사한 묶음만의 수치.", "",
        "| 자료 | 유형 | 조건 | 정답 전→후 / 전체 | 교정 / 원 오답 | 손상 | 오류·잘림 "
        "| 수정0 | RD step |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *["| " + " | ".join(row) + " |" for row in display], "",
        "## 실제 첫 출력 토큰 진단", "",
        "전체 분모를 유지한 별도 집계. 실제 generated_token_ids[0]와 정답 후보의 "
        "correct_first_token_id 비교이며 문자 첫자리를 쓰지 않음. 선정/개입 변경0.", "",
        "| 자료 | 유형 | 조건 | 첫 token 일치 | 전체 | 교정/원 오답 | 손상 | 오류·잘림 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *["| " + " | ".join(row) + " |" for row in prefix_display], "",
        "첫 토큰 일치 원 오답 중 미교정 반례: " + "; ".join(
            row["case_id"] + " (정답" + row["correct_answer"] + ", "
            + numeric_display(row["before_answer"]) + "→"
            + numeric_display(row["after_answer"]) + ")" for row in counterexamples), "", LIMIT, "",
        "frozen audit_run으로 실제 FULL 재감사. 모델 생성·원source·큐·상태 변경0.", ""])
    return document, readme


def save_export(items, *, root=ROOT, output=OUTPUT):
    destination = (Path(root).resolve() / output).resolve()
    if not destination.is_relative_to(Path(root).resolve() / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_directory_only")
    landing([{**item, "export_name": "preview.json"} for item in items])
    destination.mkdir(parents=True, exist_ok=True)
    rendered = []
    for item in items:
        raw = encoded(item)
        name = "decode_transfer_" + item["archive_sha256"][:12] + "_" + sha(raw)[:12] + ".json"
        path = destination / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Immutable_scientific_export_changed")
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
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    items = [read_actual(run, checkpoint=args.checkpoint, plan=plan, state=state)
             for run in args.run]
    saved = save_export(items) if args.save and items else []
    print(json.dumps({"verified_complete_chunks": len(items), "planned_conditions":
        sum(i["planned_conditions"] for i in items), "actual_generations":
        sum(i["actual_generations"] for i in items), "new_model_generation_calls": 0,
        "status": "verified_export" if items else "waiting_no_complete_transfer_chunks",
        "saved_paths": saved}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

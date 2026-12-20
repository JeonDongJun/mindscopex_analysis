"""Presentation report for the sealed L63 warranty-bank transfer, fresh FULL audit."""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import prepare_targeted_fixed_bank_transfer_l63_v2_20261007 as auditor  # noqa: E402

OUTPUT = "results/analysis/presentation/2026-10-07/l63_transfer"


def counts(bundles):
    groups, identities, examples = defaultdict(list), set(), []
    bank_keys = set()
    for bundle in bundles:
        asset, rows = bundle["asset"], bundle["rows"]
        bank_keys.add((tuple(asset["fixed_bank"]["feature_ids"]), asset["alpha"],
                       asset["layer_zero_based"]))
        cases = {c["case_id"]: c for c in asset["cases"]}
        baseline = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
        lookup = {(r["case_id"], r["arm"]): r for r in rows}
        attempts = bundle["attempts"]
        for cid, case in cases.items():
            if cid in identities:
                raise ValueError("Transfer_inputs_must_be_unique_across_chunks")
            identities.add(cid)
            before = baseline[cid]
            for arm in auditor.science.ARMS:
                row = lookup.get((cid, arm))
                attempt = next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, arm))
                groups[case["transfer_scope"], arm].append((case, before, row, attempt))
            after = lookup.get((cid, "fixed_bank"))
            if after and (before["answer_label"] != after["answer_label"]
                          or before["answer_label"] != "correct"):
                examples.append({
                    "case_id": cid, "scope": case["transfer_scope"],
                    "type": case["primary_type"], "condition": case["condition"],
                    "question_verbatim": case.get("question", case["prompt"]),
                    "gold": case["correct_answer"], "before": before["answer"],
                    "after": after["answer"], "before_label": before["answer_label"],
                    "after_label": after["answer_label"],
                    "actual_edit_l2": after["actual_edit_l2"],
                    "active_edit": after["actual_edit_l2"] > 0,
                    "new_generations": after["generation_calls"],
                })
    if len(bank_keys) > 1:
        raise ValueError("Same_sealed_ids_alpha_and_layer_required_for_transfer_comparison")
    summaries = []
    for (scope, arm), items in sorted(groups.items()):
        available = [(b, r) for _, b, r, _ in items if r is not None]
        summaries.append({
            "scope": scope, "arm": arm, "planned_inputs": len(items),
            "available_inputs": len(available), "unavailable_inputs": len(items) - len(available),
            "baseline_correct": sum(b["answer_label"] == "correct" for b, _ in available),
            "intervention_correct": sum(r["answer_label"] == "correct" for _, r in available),
            "wrong_opportunities": sum(b["answer_label"] in {"lure", "other"}
                                       for b, _ in available),
            "active_rescues": sum(b["answer_label"] in {"lure", "other"}
                                  and r["answer_label"] == "correct"
                                  and r["actual_edit_l2"] > 0 for b, r in available),
            "correct_damaged": sum(b["answer_label"] == "correct"
                                   and r["answer_label"] != "correct" for b, r in available),
            "invalid_or_truncated": sum(r["answer_label"] in {"invalid", "truncated"}
                                        for _, r in available),
            "active_inputs": sum(r["actual_edit_l2"] > 0 for _, r in available),
            "actual_generations": sum(r["generation_calls"] for _, r in available),
            "aliases": sum(a["status"] == "aliased" for _, _, _, a in items),
        })
    return {"unique_inputs": len(identities), "counts": summaries,
            "examples": examples, "completed_chunks": len(bundles)}


def read_actual(run, *, plan, state, checkpoint=None):
    proof = auditor.audit_run(run, plan=plan, state=state, checkpoint=checkpoint)
    run = Path(proof["run_dir"])
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = auditor.load_inputs(config)
    values = {}
    for name in ("response_ledger.json", "attempt_ledger.json"):
        raw = (run / "artifacts" / name).read_bytes()
        if auditor.planner.digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Post_FULL_audit_transfer_member_changed")
        values[name] = json.loads(raw)
    return {"asset": asset, "rows": values["response_ledger.json"],
            "attempts": values["attempt_ledger.json"], "proof": proof}


def view(data):
    def escape(value):
        return html.escape(str(value))

    labels = {"normal_math": "일반 계산",
              "typepilot_whole_family_held_development": "다른 문제군 · 내부 검증"}
    lines = []
    for row in data["counts"]:
        if row["arm"] in {"baseline", "identity"}:
            continue
        arm = "고정 특징 8개" if row["arm"] == "fixed_bank" else row["arm"]
        lines.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in (
            labels[row["scope"]], arm,
            f"{row['baseline_correct']} → {row['intervention_correct']} / "
            f"{row['available_inputs']}", row["active_rescues"], row["correct_damaged"],
            row["active_inputs"], row["unavailable_inputs"])) + "</tr>")
    bubbles = []
    for case in data["examples"][:6]:
        bubbles.append(
            "<article class='bubble'><p>" + escape(case["question_verbatim"]) + "</p><p>"
            + f"실제 답 {escape(case['before'])} → {escape(case['after'])} · "
            + f"정답 {escape(case['gold'])} · {escape(case['after_label'])}</p></article>")
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>고정 특징의 다른 문제 검증</title><style>"
        "body{font-family:system-ui;max-width:1100px;margin:36px auto;padding:0 20px;"
        "line-height:1.6;color:#17243a}table{border-collapse:collapse;width:100%}"
        "th,td{text-align:left;padding:10px;border-bottom:1px solid #ddd}"
        "th{background:#eef2f8}.bubble{background:#edf3fc;border-radius:18px;"
        "padding:16px 22px;margin:22px 0}small{color:#5b687c}</style>"
        "<a href='../report.html'>전체 결과</a><h1>고정 특징의 다른 문제 검증</h1>"
        "<p>63층 특징 8개 · 강도 1.25 고정 · 답 설명 없이 실제 숫자 비교</p>"
        f"<p>완료 {data['completed_chunks']}/4묶음 · 실제 입력 {data['unique_inputs']}개. "
        "완료된 입력만 집계, 미완료 묶음은 제외.</p>"
        "<table><tr><th>문항</th><th>개입</th><th>정답 수</th><th>오답 교정</th>"
        "<th>정답 손상</th><th>실제 수정</th><th>확보불가</th></tr>"
        + "".join(lines) + "</table>"
        "<p>무작위 방향은 각 문항의 고정 8개 억제와 수정 크기를 맞춘 대조. "
        "이미 맞힌 문항의 무수정 유지는 새 함정 교정이 아님.</p>"
        "<h2>실제 문제와 답</h2>" + "".join(bubbles)
        + "<p>발견용 보증 문항의 4→7은 이 표의 새 검증 문항에 포함하지 않음. "
        "내부 합성 검증이며 독립 외부 벤치마크 성능으로 일반화하지 않음.</p>"
        "<p>63층은 마지막 층. 함정 특징인지 숫자 출력 편향인지 구분 필요. "
        "발견 실험의 무작위 대조는 24개 크기에 맞췄으므로, "
        "그 대조가 8개 억제와 같은 크기였다고 설명하지 않음.</p>"
        "<p><a href='metrics.json'>감사·출처·전체 수치</a> · "
        "<a href='counts.csv'>집계 CSV</a> · <a href='examples.csv'>실제 예시 CSV</a></p></html>"
    )


def save(data, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    auditor.atomic_json(output / "metrics.json", data)
    for name, rows in (("counts.csv", data["counts"]), ("examples.csv", data["examples"])):
        if not rows:
            continue
        with (output / name).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "report.html").write_text(view(data), encoding="utf8")
    lines = ["# 고정 특징의 다른 문제 검증", "", "[표·실제 예시](report.html)", "",
             "63층 특징 8개·강도 1.25 고정. 새 결과로 특징을 다시 고르지 않음.", "",
             "| 문항 | 개입 | 정답 수 | 오답 교정 | 정답 손상 |", "|---|---|---|---|---|"]
    for row in data["counts"]:
        if row["arm"] == "fixed_bank":
            lines.append(f"| {row['scope']} | 특징 8개 | "
                         f"{row['baseline_correct']}→{row['intervention_correct']} / "
                         f"{row['available_inputs']} | {row['active_rescues']} | "
                         f"{row['correct_damaged']} |")
    lines += ["", f"완료 {data['completed_chunks']}/4묶음. 실제 입력 {data['unique_inputs']}개.",
              "다른 문제군의 내부 검증과 일반 계산을 분리. 미완료·확보불가는 분모 별도.",
              "무작위 대조는 새 문항의 고정 8개 억제 크기에 맞춤.",
              "발견 사례의 4→7은 새 검증으로 재집계하지 않음. 마지막 층의 숫자 편향 가능성 유지.",
              "", "[감사와 원본 SHA](metrics.json) · [예시 CSV](examples.csv)"]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    plan, state = json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes())
    bundles = []
    for job in plan["jobs"]:
        if not job["id"].startswith(auditor.science.PREFIX):
            continue
        current = state["jobs"].get(job["id"], {})
        if current.get("status") != "succeeded":
            continue
        bundles.append(read_actual(current["run_dir"], plan=plan, state=state,
                                   checkpoint=args.checkpoint))
    data = counts(bundles)
    data.update(status="presentation_from_fresh_FULL_l63_transfer_audits",
                source_proofs=[b["proof"] for b in bundles],
                source_RD_matches_K24_not_K8=True, recipient_RD_matches_fixed_K8=True)
    if args.save:
        save(data, ROOT / OUTPUT)
    print(json.dumps({"completed_chunks": len(bundles), "unique_inputs": data["unique_inputs"],
                      "counts": data["counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

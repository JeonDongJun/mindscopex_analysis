"""Read-only presentation export of freshly verified native cat-v4 LOFO24."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import prepare_targeted_cat_v4_leave_one_out_20261007 as frozen  # noqa: E402
from scripts import prepare_targeted_cat_v4_leave_one_out_v2_20261007 as transport  # noqa: E402
from scripts.prepare_targeted_reasoning_budget_proposals_20261007 import resolve_run  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/cat_v4_lofo"
STATUS = "verified_FULL_native_cat_v4_prospective_LOFO24"
V2_STATUS = "verified_FULL_native_cat_v4_prospective_LOFO24_transport_v2"
LIMIT = (
    "이미 본 고양이 함정 한 문항에서, 기존 24개 특징 묶음의 조합을 점검한 개발용 실험입니다. "
    "하나를 뺐을 때 교정 효과가 사라지는지는 이 묶음 안에서의 필요성이지, "
    "단독 효과·최소 조합·모든 함정의 공통 특징을 뜻하지 않습니다. "
    "강도 1.25와 55층은 미리 고정했습니다. 정상 문항 네 개는 원 실험과의 연결을 확인하는 "
    "기준이며, 모든 제외 조건의 안전성을 검증한 자료는 아닙니다. "
    "과거 결과 네 개와 동일 개입 재사용 두 개는 새 추론이나 독립 반복으로 세지 않습니다. "
    "과거 첫 출력층 기록이 없다는 한계도 그대로 남깁니다."
)


def encoded(value):
    return frozen.encoded(value)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_completion_identity(config, asset, manifest, log, n_rows):
    """Additional attestation; original frozen science auditor is never patched."""
    name = asset["run_name"]
    job = config["run"]["job"]
    prefix = transport.science.PREFIX if job == transport.science.JOB else frozen.science.PREFIX
    if (
        job not in (frozen.science.JOB, transport.science.JOB)
        or config["run"]["name"] != name
        or not name.startswith(prefix)
        or manifest.get("job") != job
        or manifest.get("run_name") != name
        or not frozen.science.v4.typed_equal(manifest.get("job_returncode"), 0)
        or manifest.get("remote_run_dir") != config["remote"]["output_root"] + "/" + name
    ):
        raise ValueError("Exact_completed_LOFO_manifest_job_name_remote_and_rc_required")
    marker = f"DONE native cat-v4 LOFO24: {n_rows} collected conditions"
    if re.search(r"^" + re.escape(marker) + r"$", log, flags=re.M) is None:
        raise ValueError("Exact_actual_LOFO_DONE_marker_required")
    return {
        "manifest_job_run_name_remote_returncode_verified": True,
        "exact_DONE_marker": marker,
        "job_log_sha256": sha(log.encode()),
        "frozen_auditor_unchanged": True,
    }


def exported_answer(row):
    if row is None:
        return {
            "available": False,
            "actual_final_answer": None,
            "raw_text": None,
            "valid_complete_answer": None,
            "correct": None,
            "evaluation_label": None,
            "generation_origin": None,
            "actual_edit_l2": None,
            "actual_post_sha256": None,
            "first_head_available": None,
        }
    valid = row["valid_complete_answer"] is True
    return {
        "available": True,
        "actual_final_answer": row["answer"] if valid else None,
        "parsed_but_incomplete_answer_not_scored": row["answer"] if not valid else None,
        "raw_text": row["raw_text"],
        "valid_complete_answer": valid,
        "correct": bool(valid and row["evaluation_label"] == "correct"),
        "evaluation_label": row["evaluation_label"],
        "generation_origin": row["generation_origin"],
        "actual_edit_l2": row["actual_edit_l2"],
        "actual_post_sha256": row["observed_post_sha256"],
        "first_head_available": row["first_head_logits"] is not None,
        "generated_token_ids": row["generated_token_ids"],
        "prompt_token_ids": row["prompt_token_ids"],
        "actual_capture_calls": row["actual_capture_calls_this_condition"],
        "reused_from_condition_key": row.get("reused_from_condition_key"),
    }


def summarize(asset, rows, proof, *, evidence):
    """Descriptive only: no ranking or subsequent bank-selection authority."""
    plan = asset["planned_execution"]
    keys = [(r["case_id"], r["arm"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("No_duplicate_condition_or_attempt_selection")
    expected = {(s["case_id"], s["arm"]) for s in plan if s["planned_execution"] != "unavailable"}
    if set(keys) != expected:
        raise ValueError("Every_prespecified_available_LOFO_condition_required")
    origins = Counter(s["planned_execution"] for s in plan)
    observed = Counter(r["generation_origin"] for r in rows)
    if any(observed[k] != n for k, n in origins.items() if k != "unavailable"):
        raise ValueError("Actual_archived_and_alias_accounting_required")
    counts = {
        "logical_conditions": len(plan),
        "actual_current_generations": origins["actual_current_generation"],
        "archived_references": origins["archived_reference"],
        "current_exact_aliases": origins["current_exact_alias"],
        "unavailable_conditions": origins["unavailable"],
        "source_baseline_bridge_inputs": 4,
        "independent_causal_inputs": 1,
    }
    for ours, theirs in (
        ("logical_conditions", "n_planned_conditions"),
        ("actual_current_generations", "n_actual_current_generations"),
        ("archived_references", "n_archived_references"),
        ("current_exact_aliases", "n_current_exact_aliases"),
        ("unavailable_conditions", "n_unavailable_conditions"),
    ):
        if not frozen.science.v4.typed_equal(counts[ours], proof[theirs]):
            raise ValueError("Fresh_audit_condition_accounting_must_match")
    lookup = {r["arm"]: r for r in rows if r["case_id"] == frozen.science.TRAP}
    baseline = exported_answer(lookup["baseline"])
    full = exported_answer(lookup["bridge_full24"])
    omissions = []
    for fid in frozen.science.FEATURES:
        candidate = exported_answer(lookup.get(f"omit_{fid}"))
        matched = exported_answer(lookup.get(f"omit_{fid}__matched_full"))
        random = [
            {"seed": seed, **exported_answer(lookup.get(f"omit_{fid}__RD_{seed}"))}
            for seed in frozen.science.SEEDS
        ]
        coefficient = float(asset["own_positive_sparse"][frozen.science.TRAP].get(str(fid), 0))
        lost = bool(
            full["correct"] is True
            and candidate["valid_complete_answer"] is True
            and candidate["correct"] is False
        )
        omissions.append(
            {
                "omitted_feature_id": fid,
                "archived_recipient_positive_retained_coefficient": coefficient,
                "active_in_original_trap": coefficient > 0,
                "same_physical_post_as_current_full": candidate["actual_post_sha256"]
                == full["actual_post_sha256"],
                "LOFO": candidate,
                "matched_full": matched,
                "RD3": random,
                "lost_full_bank_rescue": lost,
                "lost_rescue_with_matched_full_correct": bool(lost and matched["correct"] is True),
                "RD3_available": sum(r["available"] for r in random),
                "RD3_completed_correct": sum(r["correct"] is True for r in random),
                "selection_authority_created": False,
            }
        )
    if asset["ordered_feature_ids"] != list(frozen.science.FEATURES) or len(omissions) != 24:
        raise ValueError("Original_all24_order_no_result_based_reselection_required")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["case_id"], row["observed_post_sha256"])].append(
            {"arm": row["arm"], "origin": row["generation_origin"]}
        )
    return {
        "schema_version": 1,
        "status": "fresh_verified_complete_LOFO_presentation_export",
        "evaluation_role": asset["evaluation_role"],
        "counts": counts,
        "baseline": baseline,
        "current_full24": full,
        "current_without35159": exported_answer(lookup["bridge_without35159"]),
        "cases_verbatim": asset["cases"],
        "omissions": omissions,
        "descriptive_counts": {
            "active_original_bank_features": sum(x["active_in_original_trap"] for x in omissions),
            "LOFO_completed_correct": sum(x["LOFO"]["correct"] is True for x in omissions),
            "LOFO_available": sum(x["LOFO"]["available"] for x in omissions),
            "lost_full_bank_rescue": sum(x["lost_full_bank_rescue"] for x in omissions),
            "lost_rescue_with_matched_full_correct": sum(
                x["lost_rescue_with_matched_full_correct"] for x in omissions
            ),
        },
        "physical_post_groups": [
            {"case_id": cid, "actual_post_sha256": post, "conditions": arms}
            for (cid, post), arms in groups.items()
        ],
        "unique_case_physical_posts": len(groups),
        "raw_rows": rows,
        "audit_evidence": evidence,
        "source_historical_head_available": False,
        "new_normal_condition_efficacy_tested": False,
        "minimum_bank_established": False,
        "type_common_or_intuition_semantic_claim": False,
        "selection_authority_created": False,
        "interpretation_limit": LIMIT,
        "model_generation_calls": 0,
        "queue_writes": 0,
    }


def read_run(run, *, root=ROOT):
    root = Path(root).resolve()
    run = resolve_run(str(run), root=root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    job = config["run"]["job"]
    if job == transport.science.JOB:
        auditor, expected_status = transport, V2_STATUS
    elif job == frozen.science.JOB:
        auditor, expected_status = frozen, STATUS
    else:
        raise ValueError("Only_original_or_transport_v2_LOFO_protocol_allowed")
    proof = auditor.audit_run(run, root=root)
    if (
        proof.get("status") != expected_status
        or proof.get("FULL_all_member_hashes_verified") is not True
        or proof.get("causal_protocol_gate") is not True
    ):
        raise ValueError("Fresh_scientific_FULL_LOFO_audit_required_before_export")
    values, hashes, receipt = frozen.verify_full_bundle(run, frozen.REQUIRED)
    if proof["archive_sha256"] != receipt["archive_sha256"]:
        raise ValueError("Scientific_audit_and_FULL_identity_changed")
    asset = values["original_cohort.json"]
    attestation = verify_completion_identity(
        config,
        asset,
        values["artifact_manifest.json"],
        (run / "artifacts/job.log").read_text(encoding="utf8"),
        len(values["response_ledger.json"]),
    )
    evidence = {
        "run_directory": run.relative_to(root).as_posix(),
        "fresh_scientific_audit": proof,
        "FULL_collection_receipt": receipt,
        "FULL_all_member_sha256": hashes,
        "source_zip_sha256": sha((run / "source.zip").read_bytes()),
        "export_completion_attestation": attestation,
        "frozen_auditor_source_sha256": sha(Path(auditor.__file__).read_bytes()),
        "frozen_driver_source_sha256": sha(Path(frozen.science.__file__).read_bytes()),
        "original_source_evidence": asset["source_evidence"],
        "transport_protocol": asset.get("transport_protocol", "original_v1"),
        "old_failed_transport_is_not_negative_science": True,
    }
    return summarize(asset, values["response_ledger.json"], proof, evidence=evidence)


def csv_bytes(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def display(answer):
    if answer["available"] is not True:
        return "미확보"
    if answer["valid_complete_answer"] is not True:
        return "중단/형식 오류"
    return str(answer["actual_final_answer"])


def outputs(report):
    flat = []
    table = []
    for item in report["omissions"]:
        row = {
            "omitted_feature_id": item["omitted_feature_id"],
            "original_positive_coefficient": item[
                "archived_recipient_positive_retained_coefficient"
            ],
            "original_feature_active": item["active_in_original_trap"],
            "LOFO_answer": item["LOFO"]["actual_final_answer"],
            "LOFO_label": item["LOFO"]["evaluation_label"],
            "LOFO_origin": item["LOFO"]["generation_origin"],
            "LOFO_actual_edit_l2": item["LOFO"]["actual_edit_l2"],
            "matched_full_answer": item["matched_full"]["actual_final_answer"],
            "matched_full_available": item["matched_full"]["available"],
            "matched_full_actual_edit_l2": item["matched_full"]["actual_edit_l2"],
            "RD3_completed_correct": item["RD3_completed_correct"],
            "RD3_available": item["RD3_available"],
            "lost_full_bank_rescue": item["lost_full_bank_rescue"],
            "same_physical_post_as_current_full": item["same_physical_post_as_current_full"],
        }
        for probe in item["RD3"]:
            row[f"RD_{probe['seed']}_answer"] = probe["actual_final_answer"]
            row[f"RD_{probe['seed']}_origin"] = probe["generation_origin"]
        flat.append(row)
        table.append(
            "<tr><td>"
            + esc(item["omitted_feature_id"])
            + "</td><td>"
            + ("활성" if item["active_in_original_trap"] else "비활성 · 동일 개입")
            + "</td><td>"
            + esc(display(item["LOFO"]))
            + "</td><td>"
            + esc(display(item["matched_full"]))
            + "</td><td>"
            + esc(" / ".join(display(r) for r in item["RD3"]))
            + "</td></tr>"
        )
    counts, descriptive = report["counts"], report["descriptive_counts"]
    trap = next(c for c in report["cases_verbatim"] if c["case_id"] == frozen.science.TRAP)
    headline = "24개 중 하나씩 제외 · 조합 효과 점검"
    html = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>고양이 특징 제외 실험</title>'
        "<style>body{font:16px/1.6 system-ui;max-width:1080px;margin:32px auto;padding:0 20px;"
        "color:#26364a}.bubble{padding:20px;background:#f1f5fa;border-radius:16px;white-space:pre-wrap;"
        "margin:18px 0}.cards{display:flex;gap:14px;flex-wrap:wrap}"
        ".card{padding:14px;background:#f5f8fa;"
        "border-radius:12px}table{border-collapse:collapse;width:100%}th,td{padding:10px;"
        "border-bottom:1px solid #ddd;text-align:left}.note{color:#586477}</style><h1>"
        + esc(headline)
        + '</h1><p class="note">완료·회수·과학적 FULL 감사를 통과한 결과만 표시</p>'
        + '<div class="bubble">실제 함정 문항 · 영어 원문\n'
        + esc(trap["prompt"])
        + "</div>"
        + '<div class="cards"><div class="card">개입 전 답<br><strong>'
        + esc(display(report["baseline"]))
        + '</strong></div><div class="card">24개 전체 억제<br><strong>'
        + esc(display(report["current_full24"]))
        + '</strong></div><div class="card">35159 제외<br><strong>'
        + esc(display(report["current_without35159"]))
        + "</strong></div></div>"
        + "<h2>하나를 빼면 교정 효과가 남을까?</h2><p>정답: "
        + esc(trap["correct_answer"])
        + " · 제외 조건 완료 정답 "
        + str(descriptive["LOFO_completed_correct"])
        + "/"
        + str(descriptive["LOFO_available"])
        + ". 동일 크기의 전체 묶음과 임의 방향 3개를 함께 비교합니다.</p>"
        + "<table><tr><th>제외한 특징 ID</th><th>원래 활성</th><th>제외 후 답</th>"
        + "<th>동일 크기 전체 묶음</th><th>임의 방향 3개 · 실제 답</th></tr>"
        + "".join(table)
        + "</table><h2>조건 수와 추론 횟수</h2><p>"
        + str(counts["logical_conditions"])
        + "개 논리 조건 = 새 실제 추론 "
        + str(counts["actual_current_generations"])
        + "회 + 과거 결과 "
        + str(counts["archived_references"])
        + "개 + 동일 개입 재사용 "
        + str(counts["current_exact_aliases"])
        + "개. 미확보 "
        + str(counts["unavailable_conditions"])
        + "개. 독립 함정 문항은 1개입니다.</p><p>"
        + esc(LIMIT)
        + "</p><p>활성 계수는 원 입력에서 남겨진 SAE 특징의 크기입니다. "
        + "계수가 크다고 답에 대한 영향력이 크다는 뜻은 아닙니다. 같은 norm이라도 "
        + "실제 벡터가 같지 않으면 재사용하지 않았습니다.</p><p>"
        + '<a href="omissions.csv">24개 제외 조건 CSV</a> · '
        + '<a href="conditions.csv">전체 조건·실제 답 CSV</a>'
        + ' · <a href="metrics.json">원문·계수·norm·FULL 검증 근거</a> · '
        + '<a href="README.md">요약</a></p></html>'
    )
    condition_rows = [
        {
            "case_id": r["case_id"],
            "arm": r["arm"],
            "generation_origin": r["generation_origin"],
            "actual_final_answer": r["answer"] if r["valid_complete_answer"] else None,
            "valid_complete_answer": r["valid_complete_answer"],
            "evaluation_label": r["evaluation_label"],
            "actual_edit_l2": r["actual_edit_l2"],
            "raw_text": r["raw_text"],
            "actual_capture_calls": r["actual_capture_calls_this_condition"],
            "head_available": r["first_head_logits"] is not None,
            "reused_from_condition_key": r.get("reused_from_condition_key"),
            "actual_post_sha256": r["observed_post_sha256"],
        }
        for r in report["raw_rows"]
    ]
    readme = (
        "# 고양이 특징 묶음 · 하나씩 제외\n\n"
        + LIMIT
        + "\n\n"
        + f"- 실제 추론 {counts['actual_current_generations']}회, "
        + f"논리 조건 {counts['logical_conditions']}개.\n"
        + f"- 과거 결과 {counts['archived_references']}개, "
        + f"동일 개입 재사용 {counts['current_exact_aliases']}개.\n"
        + "- 임의 방향은 같은 물리적 수정 크기를 맞춘 3개 대조입니다.\n"
        + "- 35159는 이 입력의 기존 묶음 안에서만 해석합니다.\n"
        + "- 원활성 계수는 영향력·의미 이름이 아닙니다. 결과로 특징을 다시 고르지 않았습니다.\n"
        + "- 새 FULL·원 source·복원 감사를 먼저 통과했습니다. "
        + "과거 head 미기록은 null로 유지했습니다.\n"
    )
    files = {
        "metrics.json": encoded(report),
        "omissions.csv": csv_bytes(flat, tuple(flat[0])),
        "conditions.csv": csv_bytes(condition_rows, tuple(condition_rows[0])),
        "README.md": readme.encode(),
        "report.html": html.encode(),
    }
    manifest = {
        "exporter_source_sha256": sha(Path(__file__).read_bytes()),
        "files": {name: sha(raw) for name, raw in files.items()},
        "source_FULL_archive_sha256": report["audit_evidence"]["fresh_scientific_audit"][
            "archive_sha256"
        ],
        "actual_current_generation_rows": counts["actual_current_generations"],
        "logical_conditions": counts["logical_conditions"],
        "new_model_generation_calls": 0,
        "queue_writes": 0,
    }
    return {**files, "report_manifest.json": encoded(manifest)}


def selected_runs(plan, state):
    selected = []
    for entry in plan["jobs"]:
        if not entry["id"].startswith(frozen.science.PREFIX):
            continue
        record = state.get("jobs", {}).get(entry["id"], {})
        if record.get("fingerprint") != fingerprint(entry):
            raise ValueError("Exact_owned_LOFO_queue_state_fingerprint_required")
        if record.get("status") == "succeeded":
            selected.append((entry, record))
    if len(selected) > 1:
        raise ValueError("No_repeated_run_selection_or_mixed_LOFO_protocol")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    run = args.run_dir
    if run is None:
        if not args.queue or not args.state:
            parser.error("--run-dir or both --queue/--state are required")
        selections = selected_runs(
            json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes())
        )
        if not selections:
            print(
                json.dumps(
                    {"status": "waiting_actual_complete_FULL", "saved": False, "GPU_calls": 0}
                )
            )
            return
        entry, record = selections[0]
        run = resolve_run(record["run_dir"], root=ROOT)
        if (ROOT / entry["config"]).read_bytes() != (run / "config.toml").read_bytes():
            raise ValueError("Actual_returned_LOFO_queue_config_changed")
    report = read_run(run)
    if args.save:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(report).items():
            (args.output / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "descriptive_counts": report["descriptive_counts"],
                "saved": args.save,
                "output": str(args.output),
                "GPU_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()

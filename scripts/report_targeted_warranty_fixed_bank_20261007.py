"""Presentation-only warranty12 view; require fresh native FULL scientific audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import prepare_targeted_warranty_fixed_bank_causal_20261007 as frozen  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/warranty_factorial_causal"
SCI_STATUS = "verified_FULL_sealed_DISC_fixed_bank_native_BF16_transfer_development"
DRIVER_SHA = "3a46a4ce312394371d3cd5189dad8a5e2820143d3e3cef323ebc9535cd196710"
HELPER_SHA = "9612aa0b06c4157d95b6e0d175260da156c0a7f824904b90718af426dfea122a"
LIMIT = (
    "이미 살펴본 보증 조건 한 계열에서 만든 사후 진단 12문항입니다. "
    "기존 63층 특징 8개와 강도 1.25를 고정해, 새 숫자·보증 규칙·문장 순서·질문 대상을 "
    "바꿔 확인했습니다. 결과를 보고 특징이나 강도를 다시 고르지 않습니다. "
    "63층은 마지막 블록이므로 초기 사고 회로나 보편적인 직관 특징의 발견을 뜻하지 않습니다. "
    "정답 7만 더 자주 출력하는 편향과, 규칙에 맞춘 교정을 구분해야 합니다. "
    "D7·제외 규칙에서는 보장/미보장 질문 모두 정답 7이라 질문 대상 구분의 증거가 아닙니다. "
    "12문항은 독립된 12개 기제나 외부 검증 데이터가 아닙니다. "
    "특징 비활성·동일 개입 재사용·미확보·중단도 따로 표시하며, 없는 답을 0으로 쓰지 않습니다."
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_support(root=ROOT):
    root = Path(root)
    frozen.verify_frozen_support(root)
    for path, expected in ((frozen.JOB_PATH, DRIVER_SHA), (frozen.SCRIPT_PATH, HELPER_SHA)):
        if sha((root / path).read_bytes()) != expected:
            raise ValueError("Exact_frozen_warranty_scientific_driver_and_auditor_required")


def answer(row, attempt):
    if row is None:
        if attempt["status"] != "unavailable":
            raise ValueError("Available_condition_must_have_an_actual_verified_row")
        return {
            "available": False,
            "actual_final_answer": None,
            "correct": None,
            "valid_complete_answer": None,
            "raw_text": None,
            "actual_edit_l2": None,
            "physical_post_sha256": None,
            "generation_calls": 0,
            "aliased": False,
            "alias_of_condition_key": None,
            "status": "unavailable",
            "control_geometry": attempt.get("control_geometry"),
        }
    valid = row["valid_complete_answer"] is True
    return {
        "available": True,
        "actual_final_answer": row["answer"] if valid else None,
        "parsed_but_incomplete_answer_not_scored": row["answer"] if not valid else None,
        "correct": bool(valid and row["answer_label"] == "correct"),
        "answer_label": row["answer_label"],
        "valid_complete_answer": valid,
        "raw_text": row["raw_text"],
        "actual_edit_l2": row["actual_edit_l2"],
        "physical_post_sha256": row["observed_post_sha256"],
        "generation_calls": row["generation_calls"],
        "aliased": attempt["status"] == "aliased",
        "alias_of_condition_key": row.get("alias_of_condition_key"),
        "status": attempt["status"],
        "control_geometry": row.get("control_geometry"),
        "actual_generated_tokens": len(row["generated_token_ids"]),
        "generated_token_ids": row["generated_token_ids"],
        "prompt_token_ids": row["prompt_token_ids"],
        "first_head_logits": row["first_head_logits"],
    }


def summarize(asset, rows, attempts, proof, *, evidence):
    expected = frozen.science.planned_attempts(asset["cases"])
    keys = [(a["case_id"], a["arm"]) for a in attempts]
    if keys != [(a["case_id"], a["arm"]) for a in expected]:
        raise ValueError("All_prespecified_condition_slots_required_without_selection")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    available = {k for k, a in zip(keys, attempts, strict=True) if a["status"] != "unavailable"}
    if len(lookup) != len(rows) or set(lookup) != available:
        raise ValueError("Unique_complete_available_actual_condition_matrix_required")
    counts = {
        "logical_conditions": len(attempts),
        "available_conditions": len(rows),
        "actual_generation_calls": sum(r["generation_calls"] for r in rows),
        "exact_physical_aliases": sum(a["status"] == "aliased" for a in attempts),
        "unavailable_conditions": sum(a["status"] == "unavailable" for a in attempts),
        "unique_inputs": len(asset["cases"]),
    }
    for ours, audited in (
        ("logical_conditions", "planned_conditions"),
        ("actual_generation_calls", "actual_generations"),
        ("exact_physical_aliases", "aliases"),
        ("unavailable_conditions", "unavailable"),
        ("unique_inputs", "cases"),
    ):
        if not frozen.frozen.typed_equal(counts[ours], proof["counts"][audited]):
            raise ValueError("Fresh_scientific_audit_accounting_must_match")
    case_results, condition_rows = [], []
    posts = defaultdict(list)
    for case in asset["cases"]:
        cid = case["case_id"]
        outputs = {
            a["arm"]: answer(lookup.get((cid, a["arm"])), a)
            for a in attempts
            if a["case_id"] == cid
        }
        before, after = outputs["baseline"], outputs["fixed_bank"]
        if before["available"] is not True or outputs["identity"]["available"] is not True:
            raise ValueError("Actual_baseline_and_identity_required_for_every_recipient")
        transition = (
            "unavailable"
            if after["available"] is not True
            else "harmed"
            if before["correct"] is True and after["correct"] is False
            else "invalid_or_truncated"
            if after["valid_complete_answer"] is not True
            else "rescued"
            if before["valid_complete_answer"] is True
            and before["correct"] is False
            and after["correct"] is True
            else "invalid_to_correct"
            if before["valid_complete_answer"] is False and after["correct"] is True
            else "preserved_correct"
            if before["correct"] is True
            else "remained_wrong"
        )
        active = None if not after["available"] else after["actual_edit_l2"] > 0
        item = {
            "case_id": cid,
            "pair_id": case["pair_id"],
            "condition": case["condition"],
            "question_target": case["question_target"],
            "warranty_policy": case["facts"]["warranty_policy"],
            "buyer_dropped_faulty_items": case["facts"]["buyer_dropped_faulty_items"],
            "total_faulty_items": case["facts"]["total_faulty_items"],
            "manufacturing_faults_among_dropped": case["facts"][
                "manufacturing_faults_among_dropped"
            ],
            "fact_sentence_order": case["fact_sentence_order"],
            "correct_answer": case["correct_answer"],
            "prompt_verbatim": case["question"],
            "question_target_CF_non_discriminative_same_gold7": bool(
                case["condition"] == "counterfactual"
                and case["correct_answer"] == "7"
                and case["same_correct_answer_as_paired_trap"] is True
            ),
            "outputs": outputs,
            "fixed_bank_transition": transition,
            "fixed_bank_physically_active": active,
            "active_rescue": transition == "rescued" and active is True,
            "active_damage": transition == "harmed" and active is True,
            "fixed_bank_wrong_answer7": bool(
                after["valid_complete_answer"] is True
                and after["actual_final_answer"] == "7"
                and after["correct"] is False
            ),
            "RD3_available": sum(outputs[f"RD_{s}"]["available"] for s in frozen.science.SEEDS),
            "RD3_correct": sum(outputs[f"RD_{s}"]["correct"] is True for s in frozen.science.SEEDS),
            "RD3_unique_physical_posts": len(
                {
                    outputs[f"RD_{s}"]["physical_post_sha256"]
                    for s in frozen.science.SEEDS
                    if outputs[f"RD_{s}"]["available"] is True
                }
            ),
        }
        case_results.append(item)
        for arm, result in outputs.items():
            condition_rows.append(
                {
                    "case_id": cid,
                    "arm": arm,
                    "correct_answer": case["correct_answer"],
                    "condition": case["condition"],
                    **result,
                }
            )
            if result["available"]:
                posts[cid, result["physical_post_sha256"]].append(arm)
    return {
        "cases": case_results,
        "conditions": condition_rows,
        "counts": counts,
        "case_ids": [c["case_id"] for c in asset["cases"]],
        "case_chunk_index": asset["case_chunk_index"],
        "physical_post_groups": [
            {"case_id": cid, "post_sha256": post, "arms": arms}
            for (cid, post), arms in posts.items()
        ],
        "unique_case_physical_posts": len(posts),
        "raw_verified_rows": rows,
        "raw_attempts": attempts,
        "source_evidence": evidence,
        "fixed_bank": asset["fixed_bank"],
        "alpha": asset["alpha"],
    }


def read_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    verify_support(root)
    run = frozen.frozen.planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if config["run"]["job"] != frozen.science.JOB:
        raise ValueError("Only_exact_frozen_warranty12_causal_job_allowed")
    proof = frozen.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if (
        proof.get("status") != SCI_STATUS
        or proof.get("causal_protocol_gate") is not True
        or proof.get("FULL_all_member_hashes_verified") is not True
    ):
        raise ValueError("Fresh_completed_native_FULL_scientific_audit_required")
    values, hashes, receipt = frozen.frozen.verify_full_bundle(run, frozen.REQUIRED)
    if proof["archive_sha256"] != receipt["archive_sha256"]:
        raise ValueError("FULL_archive_identity_changed_after_scientific_audit")
    asset, manifest = values["original_cohort.json"], values["artifact_manifest.json"]
    marker = (
        f"DONE fixed-bank native transfer L63: {proof['counts']['actual_generations']}/"
        f"{proof['counts']['planned_conditions']} generated"
    )
    if (
        manifest.get("job") != frozen.science.JOB
        or manifest.get("run_name") != config["run"]["name"]
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
        or not frozen.frozen.typed_equal(manifest.get("job_returncode"), 0)
        or marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines()
    ):
        raise ValueError("Exact_job_manifest_and_completed_restored_DONE_required")
    evidence = {
        "run_directory": run.relative_to(root).as_posix(),
        "fresh_scientific_audit": proof,
        "FULL_collection_receipt": receipt,
        "FULL_all_member_sha256": hashes,
        "source_zip_sha256": sha((run / "source.zip").read_bytes()),
        "config_sha256": sha((run / "config.toml").read_bytes()),
        "native_BF16_source_head_and_whole_weights_audited": True,
        "original_positive_DISC_bank": asset["bank_authority"],
        "recipient_actual_OFF_source": asset["recipient_source"],
        "frozen_driver_sha256": DRIVER_SHA,
        "frozen_auditor_sha256": HELPER_SHA,
    }
    return summarize(
        asset,
        values["response_ledger.json"],
        values["attempt_ledger.json"],
        proof,
        evidence=evidence,
    )


def group_counts(cases):
    result = []
    dimensions = (
        "condition",
        "question_target",
        "warranty_policy",
        "buyer_dropped_faulty_items",
        "correct_answer",
        "fact_sentence_order",
    )
    for dimension in dimensions:
        values = sorted({json.dumps(c[dimension], ensure_ascii=False) for c in cases})
        for value in values:
            selected = [c for c in cases if json.dumps(c[dimension], ensure_ascii=False) == value]
            result.append(
                {
                    "dimension": dimension,
                    "value": json.loads(value),
                    "actual_verified_inputs": len(selected),
                    "baseline_correct": sum(
                        c["outputs"]["baseline"]["correct"] is True for c in selected
                    ),
                    "fixed_bank_available": sum(
                        c["outputs"]["fixed_bank"]["available"] for c in selected
                    ),
                    "fixed_bank_correct": sum(
                        c["outputs"]["fixed_bank"]["correct"] is True for c in selected
                    ),
                    "active_rescues": sum(c["active_rescue"] for c in selected),
                    "damage": sum(c["fixed_bank_transition"] == "harmed" for c in selected),
                    "wrong_answer7": sum(c["fixed_bank_wrong_answer7"] for c in selected),
                    "RD3_available": sum(c["RD3_available"] for c in selected),
                    "RD3_correct": sum(c["RD3_correct"] for c in selected),
                }
            )
    return result


def collect(plan, state, *, root=ROOT, reader=read_run, checkpoint=None):
    root = Path(root).resolve()
    candidates = [j for j in plan["jobs"] if j["id"].startswith(frozen.science.PREFIX)]
    if len(candidates) > 2 or len({j["id"] for j in candidates}) != len(candidates):
        raise ValueError("Only_two_prespecified_warranty_chunks_no_reruns_or_duplicates")
    completed, statuses = [], []
    for job in candidates:
        config = tomllib.loads((root / job["config"]).read_text(encoding="utf8"))
        if config["run"] != {"name": job["id"], "job": frozen.science.JOB}:
            raise ValueError("Canonical_same_frozen_job_definition_required")
        record = state.get("jobs", {}).get(job["id"], {})
        if record.get("fingerprint") != fingerprint(job):
            raise ValueError("Exact_queue_state_definition_fingerprint_required")
        status = {"job_id": job["id"], "state_status": record.get("status"), "available": False}
        if record.get("status") == "succeeded":
            run = frozen.frozen.planner.repository_run(record["run_dir"], root)
            if (run / "config.toml").read_bytes() != (root / job["config"]).read_bytes():
                raise ValueError("Actual_completed_definition_config_required")
            item = reader(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
            completed.append(item)
            status.update(
                available=True,
                run_directory=str(run),
                archive_sha256=item["source_evidence"]["FULL_collection_receipt"]["archive_sha256"],
            )
        statuses.append(status)
    if len({r["case_chunk_index"] for r in completed}) != len(completed):
        raise ValueError("No_duplicate_case_chunk_or_result_selection")
    if completed and any(
        not frozen.frozen.typed_equal(r["fixed_bank"], completed[0]["fixed_bank"])
        or r["alpha"] != 1.25
        for r in completed
    ):
        raise ValueError("Same_sealed_K8_bank_and_strength_all_chunks_required")
    cases = [
        c
        for chunk in sorted(completed, key=lambda c: c["case_chunk_index"])
        for c in chunk["cases"]
    ]
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("No_duplicate_or_independent_replication_case_claim")
    return {
        "schema_version": 1,
        "status": "fresh_verified_warranty12_presentation_export",
        "planned_unique_inputs": 12,
        "planned_logical_conditions": 72,
        "actual_verified_inputs": len(cases),
        "source_family_count": 1,
        "complete_all12": len(cases) == 12,
        "source_statuses": statuses,
        "jobs_registered": len(candidates),
        "chunks": completed,
        "cases": cases,
        "conditions": [r for chunk in completed for r in chunk["conditions"]],
        "counts": {
            key: sum(chunk["counts"][key] for chunk in completed)
            for key in (
                "logical_conditions",
                "available_conditions",
                "actual_generation_calls",
                "exact_physical_aliases",
                "unavailable_conditions",
                "unique_inputs",
            )
        },
        "group_counts": group_counts(cases),
        "interpretation_limit": LIMIT,
        "outcomes_used_for_feature_or_case_selection": False,
        "source_rows_or_gates_modified": False,
        "independent_final_validation": False,
        "model_generation_calls": 0,
        "queue_writes": 0,
    }


def csv_bytes(rows, columns):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def display(result):
    return (
        "미확보"
        if result["available"] is not True
        else "중단/형식 오류"
        if result["valid_complete_answer"] is not True
        else str(result["actual_final_answer"])
    )


def outputs(report):
    flat, html_rows, bubbles = [], [], []
    for case in report["cases"]:
        row = {k: v for k, v in case.items() if k != "outputs"}
        for arm, result in case["outputs"].items():
            row[arm + "_answer"] = result["actual_final_answer"]
            row[arm + "_available"] = result["available"]
            row[arm + "_physical_l2"] = result["actual_edit_l2"]
        flat.append(row)
        html_rows.append(
            "<tr>"
            + "".join(
                "<td>" + esc(v) + "</td>"
                for v in (
                    case["buyer_dropped_faulty_items"],
                    case["warranty_policy"],
                    case["condition"],
                    case["question_target"],
                    case["correct_answer"],
                    display(case["outputs"]["baseline"]),
                    display(case["outputs"]["fixed_bank"]),
                    " / ".join(display(case["outputs"][f"RD_{s}"]) for s in frozen.science.SEEDS),
                    case["fixed_bank_transition"],
                )
            )
            + "</tr>"
        )
        bubbles.append(
            '<article class="bubble"><b>'
            + esc(case["case_id"])
            + "</b><p>"
            + esc(case["prompt_verbatim"])
            + "</p><p>정답 "
            + esc(case["correct_answer"])
            + " · 개입 전 "
            + esc(display(case["outputs"]["baseline"]))
            + " → 특징 억제 "
            + esc(display(case["outputs"]["fixed_bank"]))
            + "</p></article>"
        )
    counts = report["counts"]
    html = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>보증 조건 특징 검증</title>'
        "<style>body{font:16px/1.6 system-ui;max-width:1150px;margin:30px auto;padding:0 20px;"
        "color:#26364a}.bubble{padding:18px;background:#f1f5fa;border-radius:16px;margin:16px 0}"
        "table{border-collapse:collapse;width:100%}th,td{padding:10px;border-bottom:1px solid #ddd;"
        "text-align:left}b{overflow-wrap:anywhere}</style>"
        "<h1>같은 특징 · 다른 보증 규칙과 질문</h1><p>"
        + f"실제 검증 {report['actual_verified_inputs']}/12문항 · "
        + f"논리 조건 {counts['logical_conditions']}/72 · "
        + f"새 추론 {counts['actual_generation_calls']}회 · "
        + f"동일 개입 재사용 {counts['exact_physical_aliases']}개 · "
        + f"미확보 개입 {counts['unavailable_conditions']}개. "
        + "실행 전·미회수 문항은 오답 0점으로 합산하지 않습니다.</p>"
        + "<table><tr><th>떨어뜨린 수</th><th>규칙</th><th>순서</th><th>질문</th><th>정답</th>"
        + "<th>개입 전</th><th>K8 억제</th><th>임의 방향 3개</th><th>변화</th></tr>"
        + "".join(html_rows)
        + "</table><p>"
        + esc(LIMIT)
        + "</p>"
        + "<h2>실제 문항 · 영어 원문</h2>"
        + "".join(bubbles)
        + '<p><a href="cases.csv">문항별 전후 답</a> · '
        + '<a href="conditions.csv">전체 조건 원문 답</a> · '
        + '<a href="groups.csv">규칙·질문·숫자별 집계</a> · '
        + '<a href="metrics.json">FULL 검증 근거</a> · '
        + '<a href="README.md">요약</a></p></html>'
    )
    columns = (
        "case_id",
        "condition",
        "question_target",
        "warranty_policy",
        "buyer_dropped_faulty_items",
        "correct_answer",
        "baseline_answer",
        "fixed_bank_answer",
        "fixed_bank_transition",
        "fixed_bank_physically_active",
        "active_rescue",
        "active_damage",
        "fixed_bank_wrong_answer7",
        "question_target_CF_non_discriminative_same_gold7",
        "RD3_available",
        "RD3_correct",
        "RD3_unique_physical_posts",
        *(f"RD_{s}_answer" for s in frozen.science.SEEDS),
        "prompt_verbatim",
    )
    readme = (
        "# 보증 조건 12문항 · 고정 63층 K8 특징 검증\n\n"
        + LIMIT
        + "\n\n"
        + f"- 실제 FULL 검증 문항 {report['actual_verified_inputs']}/12.\n"
        + f"- 확인된 논리 조건 {counts['logical_conditions']}/72, "
        + f"실제 추론 {counts['actual_generation_calls']}회.\n"
        + f"- 동일 물리 개입 재사용 {counts['exact_physical_aliases']}개, "
        + f"미확보 {counts['unavailable_conditions']}개.\n"
        + "- 규칙·질문·문장 순서·숫자 집계는 같은 12문항을 다르게 나눈 표이며 서로 더하지 않음.\n"
        + "- 미확보/중단의 답은 null. "
        + "입력별 임의 방향 3개의 크기는 해당 입력 K8 실제 변화량에 맞춤.\n"
    )
    files = {
        "metrics.json": frozen.encoded(report),
        "cases.csv": csv_bytes(flat, columns),
        "conditions.csv": csv_bytes(
            report["conditions"],
            (
                "case_id",
                "arm",
                "condition",
                "correct_answer",
                "status",
                "available",
                "actual_final_answer",
                "valid_complete_answer",
                "correct",
                "answer_label",
                "generation_calls",
                "aliased",
                "alias_of_condition_key",
                "actual_edit_l2",
                "physical_post_sha256",
                "actual_generated_tokens",
                "parsed_but_incomplete_answer_not_scored",
                "raw_text",
            ),
        ),
        "groups.csv": csv_bytes(
            report["group_counts"],
            (
                "dimension",
                "value",
                "actual_verified_inputs",
                "baseline_correct",
                "fixed_bank_available",
                "fixed_bank_correct",
                "active_rescues",
                "damage",
                "wrong_answer7",
                "RD3_available",
                "RD3_correct",
            ),
        ),
        "README.md": readme.encode(),
        "report.html": html.encode(),
    }
    files["report_manifest.json"] = frozen.encoded(
        {
            "exporter_source_sha256": sha(Path(__file__).read_bytes()),
            "scientific_driver_sha256": DRIVER_SHA,
            "scientific_auditor_sha256": HELPER_SHA,
            "files": {n: sha(r) for n, r in files.items()},
            "actual_verified_inputs": report["actual_verified_inputs"],
            "model_generation_calls": 0,
            "queue_writes": 0,
            "scientific_FULL_required": True,
        }
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    verify_support()
    result = collect(
        json.loads(args.queue.read_bytes()),
        json.loads(args.state.read_bytes()),
        checkpoint=args.checkpoint,
    )
    if args.save and result["actual_verified_inputs"]:
        DEFAULT.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(result).items():
            (DEFAULT / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "actual_verified_inputs": result["actual_verified_inputs"],
                "counts": result["counts"],
                "saved": bool(args.save and result["actual_verified_inputs"]),
                "output": str(DEFAULT),
                "source_statuses": result["source_statuses"],
                "model_generation_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()

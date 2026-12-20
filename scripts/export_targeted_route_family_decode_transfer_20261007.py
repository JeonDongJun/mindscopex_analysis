"""Descriptive all12 route view; only the frozen own FULL auditor grants export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = "results/analysis/presentation/2026-10-07/route_family_decode_transfer"
JOB = "targeted_route_family_decode_transfer"
STATUS = "verified_FULL_fixed_L55_K24_decode_only_known_route_family_all12_diagnostic"
ROLE = "posthoc_same_known_route_family_fixed_L55_K24_decode_only_all12_replication"
SCOPE = "known_route_family_posthoc_all12_replication"
SEMANTIC_GROUP = "resource_constrained_path"
DATASET_PATH = "experiments/assets/targeted_route_factorial_20261007_v1.json"
DATASET_SHA = "7bb33d754882f262000b895c83163344b649b8e0a5005e2e34b656e9919d7ada"
PINS = {
    "experiments/jobs/targeted_route_family_decode_transfer.py":
        "c484376e769a1f7d25dfbaf1f23e031816343a2ca090c8c0c90b5f81628af21c",
    "scripts/prepare_targeted_route_family_decode_transfer_20261007.py":
        "73d21b3631ca392c8255dd4814b8805358ac40f3bae1f087b9e4b4dae3a9ec41",
}
ARMS = ("baseline", "identity", "decode_only:K24", "decode_only:RD_19101",
        "decode_only:RD_19102", "decode_only:RD_19103")
GOLDS = {f"route_factorial_r{i}__{condition}": gold
         for i, pair_gold, cf_gold in ((1, "8", "2"), (2, "15", "4"),
                                      (3, "6", "13"), (4, "2", "5"))
         for condition, gold in (("trap", pair_gold), ("clean", pair_gold),
                                 ("counterfactual", cf_gold))}
LIMIT = (
    "이미 관찰한 경로 문제 계열의 사후 진단: 4가지 사실 설정, 각 함정·대조·전제/질문 변경 "
    "3문항이며 알려진 의미 계열은 1개. 12개의 독립 문제틀이나 새 최종 벤치마크가 아님. "
    "원 발견용 함정의 생성 중 개입에서 확인한 55층 K24·강도1.25를 그대로 적용. "
    "이 12문항의 오답·추론 성공·전제 변경 결과로 문항, 특징, 층, 강도, 시점을 고르지 않음. "
    "대조 문항은 사실 순서만 정돈한 문항이며 ‘대조’라는 이름이 정답을 보장하지 않음. "
    "입력 처리와 첫 출력 토큰은 그대로 유지. 첫 토큰이 정답 후보와 같은지 여부는 실제 "
    "token ID로 나눈 사후 진단이며 선정 조건이 아님. 무작위3방향은 각자의 현재 경로에서 "
    "가상 K24 수정량에 맞춘 대조이지 K24 전체 경로의 동일 수정량 비교가 아님. "
    "비활성, 출력 오류, 잘림, 정답 손상도 전체 분모에 포함. 기술 검증 통과는 성능 개선과 별개."
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def typed(left, right):
    return encoded(left) == encoded(right)


def _hex(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _tokens(value):
    return isinstance(value, list) and all(type(v) is int and v >= 0 for v in value)


def _norm(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def numeric_display(value):
    text = str(value).strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(marker):
                text = text[:-len(marker)].strip()
                break
        else:
            return text or "빈 출력"


def presentation_data(proof, asset, rows, attempts, trajectories):
    """No model/SAE load or candidate selection; FULL authority must precede this."""
    gates = ("technical_completed", "causal_protocol_gate", "identity_passed",
             "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
             "FULL_all_member_hashes_verified", "known_same_family_posthoc_replication",
             "all12_outcome_unselected")
    authority = asset.get("bank_authority", {})
    source = asset.get("recipient_source", {})
    bank = asset.get("bank", {})
    if (proof.get("status") != STATUS or proof.get("job") != JOB
            or any(proof.get(g) is not True for g in gates)
            or proof.get("independent_final_validation") is not False
            or proof.get("new_feature_fit") is not False
            or not typed(proof.get("layer"), 55) or not _hex(proof.get("archive_sha256"))
            or not typed(asset.get("alpha"), 1.25)
            or not typed(asset.get("layer_zero_based"), 55)
            or asset.get("phases") != ["decode_only"] or asset.get("evaluation_role") != ROLE
            or asset.get("recipient_scope") != SCOPE
            or asset.get("recipient_outcomes_used_for_selection") is not False
            or asset.get("old_transfer_authority_flag_modified") is not False
            or source.get("dataset_sha256") != DATASET_SHA
            or source.get("all12_recipients_used") is not True
            or source.get("behavior_or_CF_selection") is not False
            or source.get("new_feature_fit") is not False
            or source.get("known_same_family_not_independent") is not True
            or authority.get("source_original_transfer_flag") is not False
            or authority.get("source_flag_modified") is not False
            or authority.get("CF_HELD_math_used_for_selection") is not False
            or authority.get("feature_strength_or_timing_search_in_transfer") is not False
            or authority.get("bank_rankings_changed") is not False
            or not typed(authority.get("bank"), bank)
            or not typed(bank.get("actual_width"), 24)
            or not _tokens(bank.get("feature_ids")) or len(bank["feature_ids"]) != 24
            or len(set(bank["feature_ids"])) != 24):
        raise ValueError("Frozen_own_FULL_all12_known_family_and_unselected_fixed_bank_required")
    cases = asset.get("cases", [])
    by_id = {c["case_id"]: c for c in cases}
    if (len(cases) != 12 or set(by_id) != set(GOLDS)
            or any(c["correct_answer"] != GOLDS[cid]
                   or c["condition"] != cid.rsplit("__", 1)[1]
                   or c["pair_id"] != cid.rsplit("__", 1)[0]
                   or c["semantic_group"] != SEMANTIC_GROUP or c["primary_type"] != "premise"
                   for cid, c in by_id.items())):
        raise ValueError("All_four_literal_fact_sets_and_twelve_original_gold_conditions_required")
    planned = [(c["case_id"], arm) for c in cases for arm in ARMS]
    expected_keys = {cid + ":" + arm for cid, arm in planned}
    if ([(r.get("case_id"), r.get("arm")) for r in rows] != planned
            or [(a.get("case_id"), a.get("arm")) for a in attempts] != planned
            or any(a.get("status") != "completed" for a in attempts)
            or any(not typed(r.get("generation_calls"), 1) for r in rows)
            or any(r.get("condition_key") != r["case_id"] + ":" + r["arm"] for r in rows)
            or set(trajectories) != expected_keys
            or any(not typed(proof.get(k), n) for k, n in (
                ("n_planned_conditions", 72), ("n_completed_generations", 72),
                ("n_aliased_conditions", 0), ("n_unavailable_conditions", 0)))):
        raise ValueError("Exactly72_actual_unique_complete_conditions_no_alias_or_unavailable")
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    records = []
    for row in rows:
        cid = row["case_id"]
        before, case = baselines[cid], by_id[cid]
        correct_first = before.get("first_head_logits", {}).get("correct_first_token_id")
        if (type(correct_first) is not int or correct_first < 0
                or not _tokens(before.get("generated_token_ids"))
                or not _tokens(row.get("generated_token_ids"))
                or row.get("evaluation_role") != ROLE
                or row.get("condition") != case["condition"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or any(type(row.get(k)) is not bool for k in
                       ("valid_complete_answer", "hit_max_tokens"))
                or row.get("answer_label") not in {"correct", "lure", "other"}
                or type(row.get("nonzero_edit_steps")) is not int
                or row["nonzero_edit_steps"] < 0):
            raise ValueError("Typed_actual_tokens_ROLE_whole_answer_and_activation_required")
        before_ids, after_ids = before["generated_token_ids"], row["generated_token_ids"]
        before_first = before_ids[0] if before_ids else None
        after_first = after_ids[0] if after_ids else None
        if after_first != before_first:
            raise ValueError("Decode_only_actual_first_generated_token_must_remain_unchanged")
        events = trajectories[row["condition_key"]]
        if not isinstance(events, list) or len(events) != len(after_ids):
            raise ValueError("One_actual_trajectory_event_per_generated_token_required")
        positive_steps, zero_steps, norms = 0, 0, []
        for event in events:
            geometry = event["control_geometry"]
            if (type(geometry.get("applied")) is not bool
                    or not _norm(geometry.get("actual_l2"))):
                raise ValueError("Typed_finite_physical_edit_geometry_required")
            if geometry["applied"]:
                if geometry.get("available") is not True:
                    raise ValueError("Unavailable_RD_is_not_a_valid_completed_control")
                norms.append(geometry["actual_l2"])
                if ":RD_" in row["arm"]:
                    target = geometry.get("hypothetical_own_K24_actual_l2")
                    if not _norm(target):
                        raise ValueError("Finite_own_trajectory_hypothetical_K24_norm_required")
                    positive_steps += target > 0
                    zero_steps += target == 0
        if sum(event["control_geometry"]["actual_l2"] > 0 for event in events) != (
                row["nonzero_edit_steps"]):
            raise ValueError("Actual_nonzero_step_denominator_must_match_trajectory")
        before_correct = before["valid_complete_answer"] and before["answer_label"] == "correct"
        correct = row["valid_complete_answer"] and row["answer_label"] == "correct"
        wrong = before["valid_complete_answer"] and before["answer_label"] in {"lure", "other"}
        records.append({
            "case_id": cid, "pair_id": case["pair_id"], "condition": case["condition"],
            "primary_type": case["primary_type"], "semantic_group": case["semantic_group"],
            "source_split": case.get("source_split"), "split": case["split"], "arm": row["arm"],
            "correct_answer": case["correct_answer"], "hypothesized_foil": case["lure_answer"],
            "designated_foil_is_observed_lure_claimed": False,
            "before_answer": before["answer"], "before_label": before["answer_label"],
            "before_valid_complete": before["valid_complete_answer"],
            "before_correct": before_correct,
            "after_answer": row["answer"], "after_label": row["answer_label"],
            "after_correct": correct, "valid_complete_answer": row["valid_complete_answer"],
            "hit_max_tokens": row["hit_max_tokens"], "raw_text_verbatim": row["raw_text"],
            "actual_generations": 1, "nonzero_edit_steps": row["nonzero_edit_steps"],
            "physical_noop": row["nonzero_edit_steps"] == 0,
            "complete_wrong_opportunity": wrong,
            "active_rescue": bool(wrong and correct and row["nonzero_edit_steps"] > 0),
            "correct_harmed": bool(before_correct and not correct),
            "baseline_first_output_token_id": before_first, "correct_first_token_id": correct_first,
            "baseline_first_token_matches_correct": before_first == correct_first,
            "first_generated_token_unchanged": True,
            "actual_edit_l2_by_applied_step": norms,
            "RD_positive_norm_matched_steps": positive_steps if ":RD_" in row["arm"] else None,
            "RD_zero_target_steps": zero_steps if ":RD_" in row["arm"] else None,
        })
    return {
        "schema_version": 1, "kind": SCOPE, "run_name": proof["run_name"],
        "archive_sha256": proof["archive_sha256"], "counts": {
            "unique_inputs": 12, "fact_settings": 4, "known_semantic_families": 1,
            "planned_conditions": 72, "actual_generations": 72, "aliases": 0, "unavailable": 0,
            "trap_inputs": 4, "clean_inputs": 4, "counterfactual_inputs": 4},
        "conditions": records, "examples": [{
            "case_id": c["case_id"], "condition": c["condition"], "pair_id": c["pair_id"],
            "question_verbatim": c.get("question", c["prompt"]), "prompt_verbatim": c["prompt"],
            "correct_answer": c["correct_answer"], "hypothesized_foil": c["lure_answer"],
            "facts": c.get("facts"), "question_target": c.get("question_target"),
            "source_evaluation_role": c.get("evaluation_role"),
        } for c in cases],
        "bank_authority": authority, "frozen_bank": bank,
        "encoder_protocol": asset.get("encoder_protocol"),
        "sae_checkpoint_receipt": asset.get("sae_checkpoint_receipt"),
        "recipient_source": source, "existing_scientific_proof": proof,
        "new_model_generation_calls": 0, "new_feature_fit": False,
        "recipient_outcomes_used_for_selection": False,
        "fixed_protocol": {"layer_zero_based": 55, "alpha": 1.25, "timing": "decode_only",
                           "native_output_head": "torch.bfloat16", "signed_TopK": 50,
                           "positive_current_recipient_contributions_only": True,
                           "bias_error_and_negative_values_preserved": True},
        "independent_final_validation": False, "interpretation_limit": LIMIT,
    }


def endpoints(data, dimension=None):
    """Partitions retain all recipients; they never choose inputs or bank settings."""
    groups = {}
    for row in data["conditions"]:
        if row["arm"] in {"baseline", "identity"}:
            continue
        key = ("all" if dimension is None else row[dimension], row["arm"])
        groups.setdefault(key, []).append(row)
    result = []
    for (stratum, arm), rows in sorted(groups.items(), key=lambda pair: str(pair[0])):
        result.append({
            "stratum": stratum, "arm": arm, "inputs": len(rows),
            "before_correct": sum(r["before_correct"] for r in rows),
            "after_correct": sum(r["after_correct"] for r in rows),
            "complete_wrong_opportunities": sum(r["complete_wrong_opportunity"] for r in rows),
            "designated_foil_opportunities": sum(r["before_valid_complete"]
                                                and r["before_label"] == "lure" for r in rows),
            "OTHER_opportunities": sum(r["before_valid_complete"]
                                       and r["before_label"] == "other" for r in rows),
            "active_rescues": sum(r["active_rescue"] for r in rows),
            "correct_harmed": sum(r["correct_harmed"] for r in rows),
            "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "physical_noop_inputs": sum(r["physical_noop"] for r in rows),
            "active_inputs": sum(not r["physical_noop"] for r in rows),
            "RD_positive_norm_matched_steps": sum(r["RD_positive_norm_matched_steps"] or 0
                                                  for r in rows),
            "RD_zero_target_steps": sum(r["RD_zero_target_steps"] or 0 for r in rows),
            "RD_available_condition_inputs": len(rows) if ":RD_" in arm else None,
        })
    return result


def read_actual(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """Intentionally expensive fresh audit; never called by the pure renderer/tests."""
    root = Path(root).resolve()
    path = Path(run_dir)
    run = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not run.is_relative_to(root / "results/runs") or not run.is_dir():
        raise ValueError("Existing_repository_run_only")
    if any(sha((root / p).read_bytes()) != expected for p, expected in PINS.items()):
        raise ValueError("Frozen_executed_own_family_runner_and_auditor_required")
    if sha((root / DATASET_PATH).read_bytes()) != DATASET_SHA:
        raise ValueError("Original_route12_literal_asset_must_remain_unchanged")
    from scripts import prepare_targeted_route_family_decode_transfer_20261007 as auditor

    proof = auditor.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    values = [json.loads((run / "artifacts" / name).read_bytes()) for name in (
        "original_cohort.json", "response_ledger.json", "attempt_ledger.json",
        "trajectory_ledger.json")]
    data = presentation_data(proof, *values)
    data["endpoint_tables"] = {
        "all": endpoints(data), "condition": endpoints(data, "condition"),
        "correct_answer": endpoints(data, "correct_answer"),
        "first_token_match": endpoints(data, "baseline_first_token_matches_correct"),
    }
    data["source_attestation"] = {
        "fresh_frozen_FULL_auditor_called": True, "current_code_sha256": PINS,
        "source_run_directory": run.relative_to(root).as_posix(), "dataset_sha256": DATASET_SHA,
        "source_zip_sha256": sha((run / "source.zip").read_bytes()),
        "config_sha256": sha((run / "config.toml").read_bytes()),
        "collection_receipt_sha256": sha((run / "collection_receipt.json").read_bytes()),
        "scientific_proof_sha256": sha(encoded(proof)),
        "exporter_sha256": sha(Path(__file__).read_bytes()),
    }
    return data


def csv_bytes(rows):
    if not rows:
        return b""
    fields = sorted({key for row in rows for key in row})
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                     if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows)
    return target.getvalue().encode("utf-8-sig")


def _table(rows):
    headings = ("구분", "조건", "정답 전→후 / 전체", "교정 / 원 완결 오답", "정답 손상",
                "오류·잘림", "수정0 입력", "RD 양수량 매칭 step")
    body = []
    for row in rows:
        stratum = {"trap": "함정", "clean": "대조", "counterfactual": "전제·질문 변경",
                   True: "첫 token 일치", False: "첫 token 다름·없음"}.get(
                       row["stratum"], row["stratum"])
        body.append((stratum, row["arm"].replace("decode_only:", ""),
                     f"{row['before_correct']} → {row['after_correct']} / {row['inputs']}",
                     f"{row['active_rescues']} / {row['complete_wrong_opportunities']}",
                     row["correct_harmed"], row["invalid_or_truncated"],
                     row["physical_noop_inputs"], row["RD_positive_norm_matched_steps"]))
    table = "<table><thead><tr>" + "".join("<th>" + html.escape(h) + "</th>" for h in headings)
    table += "</tr></thead><tbody>" + "".join("<tr>" + "".join(
        "<td>" + html.escape(str(cell)) + "</td>" for cell in row) + "</tr>" for row in body)
    return table + "</tbody></table>", headings, body


def landing(data, *, export_name):
    if not data.get("conditions") or len(data["conditions"]) != 72:
        raise ValueError("Only_complete72_verified_export_is_rendered")
    title = "경로 문제 12문항 · 고정 특징의 생성 중 개입"
    sections, markdown = [], ["# " + title, "", "[표·문항 말풍선](report.html)", "",
        "완료12/12입력, 계획72/실제72생성. 같은 상태 재사용0, 확보 불가0.", "",
        "4가지 사실 설정×함정·대조·전제/질문 변경. 알려진 의미 계열1개이며 독립 문제틀12개가 아님."]
    partitions = (("전체 결과", None), ("함정·대조·전제/질문 변경", "condition"),
                  ("정답 숫자별", "correct_answer"),
                  ("원 답 첫 출력 token의 일치 여부", "baseline_first_token_matches_correct"))
    for heading, dimension in partitions:
        table, columns, body = _table(endpoints(data, dimension))
        sections.append("<h2>" + heading + "</h2><div class='scroll'>" + table + "</div>")
        markdown.extend(["", "## " + heading, "", "| " + " | ".join(columns) + " |",
                         "| " + " | ".join("---" for _ in columns) + " |",
                         *["| " + " | ".join(str(cell) for cell in row) + " |" for row in body]])
    lookup = {r["case_id"]: r for r in data["conditions"] if r["arm"] == "decode_only:K24"}
    examples = []
    for case in data["examples"]:
        row = lookup[case["case_id"]]
        flag = " · 잘림" if row["hit_max_tokens"] else (
            " · 출력 오류" if not row["valid_complete_answer"] else "")
        examples.append("<article><h3>" + html.escape(case["case_id"]) + "</h3><p class='bubble'>"
            + html.escape(case["question_verbatim"]) + "</p><p>정답 "
            + html.escape(case["correct_answer"]) + " · 원 답 "
            + html.escape(numeric_display(row["before_answer"])) + " → K24 "
            + html.escape(numeric_display(row["after_answer"]) + flag) + "</p></article>")
    source = data.get("source_attestation", {})
    provenance = json.dumps({"archive_sha256": data["archive_sha256"],
                             "dataset_sha256": DATASET_SHA, **source},
                            ensure_ascii=False, indent=2, sort_keys=True)
    document = ("<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'><title>" + title
        + "</title><style>body{max-width:1180px;margin:32px auto;padding:0 20px;"
        "font-family:Malgun Gothic,Arial;line-height:1.6;color:#263447;background:#fafbfc}"
        "table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;"
        "text-align:left}th{background:#eaf0f7}.scroll{overflow:auto}.cases{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:14px}article{background:white;"
        "border:1px solid #dce3ed;border-radius:14px;padding:16px}.bubble{white-space:pre-wrap;"
        "background:#eef4fa;border-radius:16px;padding:14px}pre{overflow:auto}</style><h1>"
        + title + "</h1><p><strong>완료12/12입력 · 계획72조건 · 실제72생성 · 상태 재사용0 · "
        "확보 불가0</strong></p><p>각 입력6조건: 원 답·무수정 확인·K24·무작위3방향. "
        "아직 없는 결과나 미완료 작업을 0점으로 넣지 않음.</p>" + "".join(sections)
        + "<p>교정은 완결된 원 오답→정답 중 실제 양수 수정이 있는 조건만 집계. "
        "원정답이 출력 오류·잘림으로 바뀐 경우도 정답 손상에 포함. RD step은 입력 분모가 아님. "
        "첫 token은 actual generated_token_ids[0]와 correct_first_token_id를 비교하며 "
        "문자 첫자리로 대체하지 않음. 어떤 문항도 이 진단으로 제외하지 않음.</p>"
        "<h2>전체 문항 · K24 전후 답</h2><div class='cases'>" + "".join(examples)
        + "</div><h2>해석 범위</h2><p>" + html.escape(LIMIT)
        + "</p><h2>원본·검증 근거</h2><p><a href='" + html.escape(export_name, quote=True)
        + "'>전체 원문·raw 응답·FULL 과학 검증 JSON</a> · <a href='README.md'>설명</a></p><pre>"
        + html.escape(provenance) + "</pre><p>모델 생성·원 source·은행·큐·상태 변경0.</p></html>")
    markdown.extend(["", LIMIT, "", "## 문항 원문과 실제 답", ""])
    for case in data["examples"]:
        row = lookup[case["case_id"]]
        markdown.extend(["### " + case["case_id"], "", case["question_verbatim"], "",
            "정답 " + case["correct_answer"] + " · 원 답 " + numeric_display(row["before_answer"])
            + " → K24 " + numeric_display(row["after_answer"]), ""])
    markdown.extend(["전체 raw·출력 오류·잘림·SHA는 [검증 JSON](" + export_name + ")에 보존.", "",
                     "고정 helper.audit_run을 통한 새로운 FULL 재감사만 export 권한. "
                     "renderer는 SAE·모델을 로딩하거나 결과를 재선별하지 않음.", "",
                     "```json", provenance, "```", ""])
    return document, "\n".join(markdown)


def _atomic(path, raw):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_export(data, *, root=ROOT, output=OUTPUT):
    destination = (Path(root).resolve() / output).resolve()
    if destination != (Path(root).resolve() / OUTPUT).resolve():
        raise ValueError("Dedicated_family_route_presentation_directory_only")
    raw = encoded(data)
    prefix = "route_family_" + data["archive_sha256"][:12] + "_" + sha(raw)[:12]
    name = prefix + ".json"
    document, readme = landing(data, export_name=name)
    tables = [{"partition": key, **row} for key, dimension in (
        ("all", None), ("condition", "condition"), ("gold", "correct_answer"),
        ("first_token", "baseline_first_token_matches_correct"))
        for row in endpoints(data, dimension)]
    files = {name: raw, prefix + "_actual72.csv": csv_bytes(data["conditions"]),
             prefix + "_endpoints.csv": csv_bytes(tables),
             prefix + "_examples.csv": csv_bytes(data["examples"])}
    for filename, content in files.items():
        path = destination / filename
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Immutable_scientific_export_changed")
    destination.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        path = destination / filename
        if not path.exists():
            _atomic(path, content)
    for filename, content in (("report.html", document), ("README.md", readme)):
        _atomic(destination / filename, content.encode("utf8"))
    return [str(destination / path) for path in (*files, "report.html", "README.md")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--checkpoint")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "waiting_actual_FULL_all12_causal_result", "saved_paths": [],
                          "new_model_generation_calls": 0}))
        return
    data = read_actual(args.run, checkpoint=args.checkpoint,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None)
    print(json.dumps({"status": "verified_export", "counts": data["counts"],
                      "new_model_generation_calls": 0,
                      "saved_paths": save_export(data) if args.save else []},
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

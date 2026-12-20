"""Read-only original-p02 own-FULL presentation; not new feature discovery."""

from __future__ import annotations

import argparse
import html
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import export_targeted_route_first_strength_20261007 as previous  # noqa: E402
from scripts import prepare_targeted_route_p02_first_decode_20261007 as authority  # noqa: E402

SCRIPT_PATH = "scripts/export_targeted_route_p02_first_decode_20261007.py"
OUTPUT = "results/analysis/presentation/2026-10-07/route_p02_first_decode"


def presentation_data(proof, asset, rows, attempts, traces):
    if (
        proof.get("status") != authority.STATUS
        or any(
            proof.get(k) is not True
            for k in (
                "causal_protocol_gate",
                "technical_completed",
                "FULL_all_member_hashes_verified",
                "known_DISC_same_family_not_generalization",
            )
        )
        or proof.get("source_p02_outcomes_used_for_selection") is not False
        or type(proof.get("n_completed_generations")) is not int
        or proof["n_completed_generations"] != 18
        or type(proof.get("n_aliased_conditions")) is not int
        or proof["n_aliased_conditions"] != 0
        or type(proof.get("n_unavailable_conditions")) is not int
        or proof["n_unavailable_conditions"] != 0
    ):
        raise ValueError("Fresh_own_p02_FULL_native_source_and_18_actual_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    baselines = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    expected = authority.science.planned_attempts(asset["cases"])
    if (
        len(cases) != 3
        or {c["pair_id"] for c in cases.values()} != {authority.PAIR}
        or {c["condition"] for c in cases.values()} != {"trap", "clean", "counterfactual"}
        or set(baselines) != set(cases)
        or len(rows) != 18
        or len(attempts) != 18
        or not authority.typed_equal(attempts, [{**a, "status": "completed"} for a in expected])
        or [(r["case_id"], r["arm"]) for r in rows]
        != [(a["case_id"], a["arm"]) for a in expected]
        or any(r["evaluation_role"] != authority.science.ROLE for r in rows)
        or set(traces) != {r["condition_key"] for r in rows}
    ):
        raise ValueError("Exact_original_p02_three_inputs_ROLE_and_actual18_matrix_required")
    conditions = []
    for row in rows:
        baseline = baselines[row["case_id"]]
        events = traces[row["condition_key"]]
        edited = [e for e in events if e["control_geometry"]["applied"]]
        item = previous.condition_data(
            row,
            events,
            baseline,
            origin="actual_current_generation",
            alpha=1.25 if row["arm"].startswith("first_decode_only:") else None,
        )
        item.update(
            unmodified_first_generated_token_matches_current_baseline=(
                row["generated_token_ids"][0] == baseline["generated_token_ids"][0]
            ),
            numeric_prefix_used_to_trigger=False,
            first_decode_input_preserved_by_native_auditor=True,
            edited_selected_positive_feature_counts=[
                len(e["control_geometry"]["selected_positive_features"])
                if "selected_positive_features" in e["control_geometry"] else None
                for e in edited
            ],
            edited_selected_positive_feature_ids=[
                [f["feature_id"] for f in e["control_geometry"]["selected_positive_features"]]
                if "selected_positive_features" in e["control_geometry"] else None
                for e in edited
            ],
        )
        if any(ordinal != 1 for ordinal in item["edited_step_ordinals"]):
            raise ValueError("Only_native_first_decode_forward_can_be_edited")
        conditions.append(item)
    summaries = []
    for cid, case in cases.items():
        own = {r["arm"]: r for r in conditions if r["case_id"] == cid}
        k24 = own["first_decode_only:K24"]
        random = [own["first_decode_only:RD_" + str(seed)] for seed in authority.science.SEEDS]
        baseline = own["baseline"]
        summaries.append(
            {
                "case_id": cid,
                "condition": case["condition"],
                "gold": k24["gold"],
                "baseline_answer": baseline["after_answer"],
                "baseline_whole_answer_correct": baseline["whole_answer_correct"],
                "K24_answer": k24["after_answer"],
                "K24_label": k24["after_label"],
                "K24_whole_answer_correct": k24["whole_answer_correct"],
                "K24_rescue_from_wrong_baseline": (
                    not baseline["whole_answer_correct"] and k24["whole_answer_correct"]
                ),
                "K24_harm_from_correct_baseline": (
                    baseline["whole_answer_correct"] and not k24["whole_answer_correct"]
                ),
                "K24_actual_nonzero_edit_steps": k24["nonzero_edit_steps"],
                "K24_edited_ordinals": k24["edited_step_ordinals"],
                "K24_selected_positive_feature_counts": k24[
                    "edited_selected_positive_feature_counts"
                ],
                "K24_baseline_edited_positions_all_EOS": k24[
                    "source_baseline_at_edited_positions_all_EOS"
                ],
                "K24_actual_edited_outputs_all_EOS": k24["actual_edited_outputs_all_EOS"],
                "RD3_answers": [r["after_answer"] for r in random],
                "RD3_correct_count": sum(r["whole_answer_correct"] for r in random),
                "RD3_actual_denominator": 3,
                "independent_final_validation": False,
            }
        )
    return {
        "schema_version": 1,
        "run_name": asset["run_name"],
        "archive_sha256": proof["archive_sha256"],
        "FULL_verified": True,
        "technical_protocol_completed": True,
        "counts": {
            "unique_inputs": 3,
            "already_known_semantic_families": 1,
            "planned_condition_slots": 18,
            "actual_current_generations": 18,
            "current_aliases": 0,
            "unavailable_conditions": 0,
            "source_reference_new_generations": 0,
            "invalid_or_truncated": sum(not r["valid_complete_answer"] for r in rows),
        },
        "case_summaries": summaries,
        "conditions": conditions,
        "examples": [
            {
                "case_id": c["case_id"],
                "condition": c["condition"],
                "question_verbatim": c.get("question", c["prompt"]),
                "prompt_verbatim": c["prompt"],
                "gold": c["correct_answer"],
                "baseline_answer": baselines[c["case_id"]]["answer"],
            }
            for c in cases.values()
        ],
        "fixed_source_bank": asset["bank"],
        "fixed_alpha": 1.25,
        "fixed_layer_zero_based": 55,
        "fixed_timing": "first_decode_only",
        "selection_used_recipient_outcomes": False,
        "new_feature_fit": False,
        "independent_final_validation": False,
        "semantic_intuition_claimed": False,
        "different_model_dtype_conditions_pooled": False,
        "hypothesis_success_not_inferred_from_completion": True,
        "new_GPU_calls_during_export": 0,
        "interpretation_limit": authority.science.LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = authority.recovered.repository_run(run_dir, root)
    proof = authority.audit_run(
        run, root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    values, _, _ = authority.frozen.verify_full_bundle(run, authority.REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, _ = authority.load_inputs(config, root=root)
    data = presentation_data(
        proof,
        asset,
        values["response_ledger.json"],
        values["attempt_ledger.json"],
        values["trajectory_ledger.json"],
    )
    data.update(model_id=config["model"]["id"], dtype=config["model"]["dtype"])
    data["source_attestation"] = {
        "actual_fresh_own_p02_FULL_auditor_called": True,
        "auditor_source_sha256": authority.core.file_sha(root / authority.SCRIPT_PATH),
        "job_source_sha256": authority.core.file_sha(root / authority.JOB_PATH),
        "exporter_source_sha256": authority.core.file_sha(root / SCRIPT_PATH),
        "pure_condition_export_source_sha256": authority.core.file_sha(root / previous.SCRIPT_PATH),
        "config_sha256": authority.core.file_sha(run / "config.toml"),
        "source_zip_sha256": authority.core.file_sha(run / "source.zip"),
        "artifact_file_sha256": proof["artifact_file_sha256"],
        "original_recipient_FULL": asset["recipient_source"],
        "original_fixed_bank_authority": asset["bank_authority"],
        "fresh_native_scientific_proof": proof,
        "original_workflow_status_not_modified": True,
    }
    return data


def report_html(data, data_name):
    def escape(value):
        return html.escape(str(value))

    labels = {"trap": "함정 문항", "clean": "대조 문항", "counterfactual": "조건 변경 문항"}
    examples = "".join(
        '<section class="bubble"><small>' + labels[c["condition"]]
        + '</small><p>' + escape(c["question_verbatim"])
        + '</p><b>정답 ' + escape(c["gold"]) + ' · 기본 출력 '
        + escape(c["baseline_answer"]) + '</b></section>' for c in data["examples"]
    )
    rows = "".join(
        '<tr><td>' + labels[c["condition"]] + '</td><td>' + escape(c["gold"])
        + '</td><td>' + escape(c["baseline_answer"]) + '</td><td><b>'
        + escape(c["K24_answer"]) + '</b></td><td>'
        + escape(" / ".join(c["RD3_answers"])) + '</td></tr>'
        for c in data["case_summaries"]
    )
    eos = [labels[c["condition"]] for c in data["case_summaries"]
           if c["K24_baseline_edited_positions_all_EOS"]]
    eos_note = (
        " · ".join(eos) + ": 기본 출력 기준 수정 위치는 문장 끝 토큰(EOS)."
        if eos else "기본 출력 기준 EOS만 수정한 문항 없음."
    )
    return (
        '<!doctype html><html lang="ko"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>경로 문제 · 다른 숫자 예시</title><style>'
        'body{font-family:"Malgun Gothic",sans-serif;color:#243342;margin:0;line-height:1.6}'
        'main{max-width:940px;margin:auto;padding:32px 24px}h1{font-size:30px}'
        '.bubble{border:1px solid #d7e1eb;border-radius:18px;background:#f4f7fa;'
        'padding:18px 22px;margin:18px 0}.bubble p{white-space:pre-wrap}'
        'small,.note{color:#5b6876}table{width:100%;border-collapse:collapse}'
        'th,td{border-bottom:1px solid #d7e1eb;padding:12px;text-align:left}'
        'th{background:#f4f7fa}a{color:#255d88}.limit{border-left:3px solid #8aa4bb;'
        'padding-left:16px;margin:28px 0}@media print{.bubble,table{break-inside:avoid}}'
        '</style><main><small>2026-10-07 · 실제 원문 · 별도 native FULL 검증</small>'
        '<h1>경로 문제 · 다른 숫자 예시</h1><p>같은 특징 묶음. 다른 정답 숫자. '
        '정답 유지와 손상 점검.</p>' + examples
        + '<h2>조건별 실제 답변</h2><table><thead><tr><th>문항</th><th>정답</th>'
        '<th>기본 출력</th><th>고정 K24</th><th>같은 크기 무작위 3개</th></tr></thead>'
        '<tbody>' + rows + '</tbody></table><p class="note">' + escape(eos_note)
        + '</p><div class="limit"><b>해석 범위</b><p>이미 알려진 같은 가족의 3문항. '
        '18회 생성은 서로 다른 조건의 결과이며 독립 문항 18개가 아님.</p>'
        '<p>기본 출력이 정답인 문항은 교정 성공이 아니라 정답 유지·손상 점검. '
        '새 특징 학습·일반화 검증 아님.</p><p>Qwen3.5-27B · native BF16 · '
        '55층 고정 K24 · α1.25 · 첫 실제 decode만 수정. 입력 값·정답 접두어를 '
        '보고 수정 위치를 고른 것이 아님.</p><p>선택 SAE 디코더 기여의 125% 차감. '
        '모델의 사고를 125% 억제하거나 재인코딩 특징값을 정확히 0으로 만든다는 뜻은 아님.'
        '</p></div><p><a href="' + escape(data_name)
        + '">실제 데이터·FULL SHA·native 검증 근거</a></p>'
        '<p class="note">새 GPU 생성 0회 · 원 실행 기록 수정 없음.</p></main></html>'
    )


def save(data, *, root=ROOT):
    raw = authority.encoded(data)
    prefix = data["run_name"] + "_" + data["archive_sha256"][:12] + "_" + authority.digest(raw)[:12]
    output = Path(root).resolve() / OUTPUT
    files = {
        prefix + ".json": raw,
        prefix + "_summary.tsv": previous.tables.previous.table_bytes(data["case_summaries"]),
        prefix + "_conditions.tsv": previous.tables.previous.table_bytes(data["conditions"]),
        prefix + "_examples.tsv": previous.tables.previous.table_bytes(data["examples"]),
        prefix + "_report.html": report_html(data, prefix + ".json").encode(),
    }
    for name, content in files.items():
        authority.frozen.save_fixed(output / name, content)
    return [str(output / name) for name in files]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = read_actual(
        args.run_dir,
        checkpoint=args.checkpoint,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    print(json.dumps({"files": save(result) if args.save else [], "counts": result["counts"]}))

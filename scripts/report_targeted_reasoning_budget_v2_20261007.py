"""Presentation-only FULL-audited V2 budget follow-ups; pending is not a result."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import (  # noqa: E402
    prepare_targeted_reasoning_budget_followup_v2_20261007 as authority,
)
from scripts import report_targeted_reasoning_budget_20261007 as old_report  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/budget_followup_v2"
SCRIPT_PATH = "scripts/report_targeted_reasoning_budget_v2_20261007.py"
AUDITOR_SHA = "373e277e03901205ec6c1ea4c37b492e88ab9154d118c9a3d1f697031ab0c480"
ROLE = "separate_recovered_typepilot_DISC_ON8192_presentation_not_common_benchmark"
LIMIT = (
    "모델마다 별도로 선정한 문항이며, 같은 문제로 모델 크기를 비교한 결과가 아닙니다. "
    "원래 96문항의 OFF64·ON4096 성능에는 합산하지 않습니다. "
    "4096토큰에서 중단된 원본과 추가 실험을 모두 보존합니다. "
    "완료·회수·FULL 감사까지 통과한 실험만 결과로 표시하며, 실행 예정은 성능 수치가 아닙니다."
)


def _pin(root):
    if authority.common.digest((Path(root) / authority.SCRIPT_PATH).read_bytes()) != AUDITOR_SHA:
        raise ValueError("Frozen_reviewed_V2_budget_FULL_auditor_required")


def _verified_json(run, name, audit):
    raw = (run / "artifacts" / name).read_bytes()
    if authority.common.digest(raw) != audit["file_sha256"][name]:
        raise ValueError("Actual_FULL_artifact_changed_after_fresh_audit")
    return json.loads(raw)


def verified_rows(run, *, root=ROOT, plan=None, state=None):
    """Fresh whole archive/source/native/head/prefix audit, never a saved sidecar."""
    root = Path(root).resolve()
    run = authority.routing.resolve_run(str(run), root=root)
    _pin(root)
    audit = authority.audit_run(run, root=root, plan=plan, state=state)
    if (audit.get("status") != "verified_complete_recovered_typepilot_separate_ON8192_followup"
            or audit.get("FULL_all_member_hashes_verified") is not True
            or audit.get("source_results_modified") is not False
            or audit.get("combine_with_full96_accuracy_allowed") is not False):
        raise ValueError("Actual_complete_separate_V2_ON8192_FULL_required")
    for name, expected in audit["file_sha256"].items():
        if (Path(name).name != name or authority.common.digest(
                (run / "artifacts" / name).read_bytes()) != expected):
            raise ValueError("Every_current_FULL_member_must_match_fresh_audit")
    asset = _verified_json(run, "cohort.json", audit)
    rows = _verified_json(run, "baselines.json", audit)
    source = {case["case_id"]: case for case in asset["cases"]}
    items = []
    for row in rows:
        case = source[row["case_id"]]
        off, clean, on = (case[key] for key in (
            "source_trap_OFF64", "source_clean_OFF64", "source_trap_ON4096"))
        prefix = authority.science.frozen.prefix_comparison(row["generated_token_ids"], on)
        if (not authority.typed_equal(prefix, row["prefix_comparison"])
                or not authority.typed_equal(row["output_tokens"], len(row["generated_token_ids"]))
                or not authority.typed_equal(row["first_head_logits"], on["first_head_logits"])
                or row["first_head_input_sha256"] != on["first_head_input_sha256"]):
            raise ValueError("Actual_prefix_token_count_and_first_head_recount_changed")
        final = row["answer"] if row["valid_complete_answer"] else None
        items.append({
            "model_id": row["model_id"], "model_revision": asset["source_model_revision"],
            "case_id": row["case_id"], "pair_id": case["pair_id"],
            "primary_type": case["primary_type"], "semantic_group": case["semantic_group"],
            "semantic_family": case["family"], "split": case["split"],
            "question_verbatim": case["question"], "prompt_verbatim": case["prompt"],
            "gold": case["correct_answer"], "designated_foil": case["lure_answer"],
            "OFF_actual_answer": off["answer"], "OFF_actual_label": off["answer_label"],
            "OFF_actual_raw_text": off["raw_text"],
            "OFF_actual_token_ids": off["generated_token_ids"],
            "clean_OFF_actual_answer": clean["answer"],
            "source_ON4096_label": on["answer_label"],
            "source_ON4096_raw_text": on["raw_text"],
            "source_ON4096_generated_tokens": len(on["generated_token_ids"]),
            "source_ON4096_generation_seconds": on["elapsed_seconds"],
            "followup_budget": 8192,
            "followup_actual_generated_tokens": len(row["generated_token_ids"]),
            "followup_generation_seconds": row["elapsed_seconds"],
            "followup_final_answer": final, "followup_answer_label": row["answer_label"],
            "followup_outcome": row["followup_outcome"],
            "followup_actual_raw_text": row["raw_text"],
            "followup_completed": row["valid_complete_answer"], "prefix_comparison": prefix,
            "prefix_proof_recomputed_from_all_actual_4096_token_IDs": True,
            "first_native_ON_head_matches_original": True,
            "source_first_head_input_sha256": on["first_head_input_sha256"],
            "followup_first_head_input_sha256": row["first_head_input_sha256"],
            "source_run_directory": case["source_evidence"]["run_dir"],
            "source_archive_sha256": case["source_evidence"]["archive_sha256"],
            "source_original_workflow": case["source_evidence"]["original_workflow"],
            "source_family_collision_recovery":
                case["source_evidence"]["family_collision_recovery"],
            "followup_run_directory": run.relative_to(root).as_posix(),
            "followup_archive_sha256": audit["archive_sha256"],
            "followup_source_zip_sha256":
                authority.common.digest((run / "source.zip").read_bytes()),
            "audit_file_sha256": audit["file_sha256"],
            "effective_generation_policy": row["effective_generation_policy"],
            "no_SAE_or_steering": True, "no_same_input_cross_model_comparison_claim": True,
            "combine_with_full96_accuracy_allowed": False,
            "first_token_OFF_wrong_vs_clean_correct_distinguishable":
                off["generated_token_ids"][0] != clean["generated_token_ids"][0],
        })
    return items, audit


def collect(plan, state, *, root=ROOT, reader=verified_rows):
    root = Path(root).resolve()
    _pin(root)
    rows, statuses = [], []
    requested = [entry for entry in plan["jobs"]
                 if entry["id"].startswith(authority.science.PREFIX)]
    if len({entry["id"] for entry in requested}) != len(requested):
        raise ValueError("Unique_budget_job_definitions_required")
    for entry in requested:
        prior = state.get("jobs", {}).get(entry["id"], {})
        record = {"job_id": entry["id"], "controller_status": prior.get("status", "not_started"),
                  "available": False, "followup_final_answer": None,
                  "followup_actual_generated_tokens": None, "followup_generation_seconds": None,
                  "queue_definition_fingerprint": fingerprint(entry)}
        statuses.append(record)
        if prior and prior.get("fingerprint") != fingerprint(entry):
            record["reason"] = "queue_state_fingerprint_mismatch"
            continue
        config = tomllib.loads((root / entry["config"]).read_text(encoding="utf8"))
        asset = authority.load_inputs(config, root=root)
        if config["run"]["name"] != entry["id"]:
            raise ValueError("Frozen_actual_budget_job_config_identity_changed")
        record.update(model_id=config["model"]["id"],
                      planned_case_ids=[case["case_id"] for case in asset["cases"]],
                      selected_subset_not_common96=True)
        if prior.get("status") != "succeeded":
            record["reason"] = "Actual_collected_complete_FULL_required"
            continue
        run = authority.routing.resolve_run(prior["run_dir"], root=root)
        if (root / entry["config"]).read_bytes() != (run / "config.toml").read_bytes():
            raise ValueError("Actual_budget_queue_and_returned_config_changed")
        actual, audit = reader(run, root=root, plan=plan, state=state)
        record.update(available=True, scientific_status=audit["status"],
                      run_directory=run.relative_to(root).as_posix(),
                      archive_sha256=audit["archive_sha256"],
                      available_result_case_ids=[r["case_id"] for r in actual])
        # A job can contain several selected inputs: actual answers belong to
        # the per-case rows, not an ambiguous job-level null answer.
        for field in ("followup_final_answer", "followup_actual_generated_tokens",
                      "followup_generation_seconds"):
            record.pop(field)
        rows.extend(actual)
    keys = [(row["model_id"], row["model_revision"], row["case_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated_case_or_best_attempt_selection_forbidden")
    return {
        "schema_version": 1, "role": ROLE, "rows": rows, "source_statuses": statuses,
        "no_pooled_all_model_accuracy": True, "source_results_modified": False,
        "combine_with_full96_accuracy_allowed": False,
        "model_generation_calls": 0, "queue_writes": 0, "SAE_loaded": False,
        "frozen_auditor_source_sha256": AUDITOR_SHA,
        "reporter_source_sha256": authority.common.digest((root / SCRIPT_PATH).read_bytes()),
        "interpretation_limit": LIMIT,
    }


def outputs(report):
    # Reuse only the old presentational formatter, never its old scientific reader.
    files = old_report.outputs(report)
    rows = report["rows"]
    cards = []
    for row in rows:
        answer = ("답변 미완료" if row["followup_final_answer"] is None
                  else row["followup_final_answer"])
        cards.append(
            '<section class="card"><h2>' + esc(row["model_id"]) + '</h2><div class="bubble">'
            + esc(row["question_verbatim"]) + '</div><p class="answer">추론 없음 '
            + esc(row["OFF_actual_answer"]) + ' → 추론 길이 추가 ' + esc(answer)
            + ' <small>(정답 ' + esc(row["gold"]) + ')</small></p><p>'
            + str(row["followup_actual_generated_tokens"]) + '토큰 · '
            + f'{row["followup_generation_seconds"]:.2f}초 · 첫 4096개 토큰 '
            + ('완전 일치' if row["prefix_comparison"]["prefix_bit_exact"] else '불일치·비교 제외')
            + '</p><p class="muted">' + esc(row["case_id"]) + '</p></section>'
        )
    waiting = [s for s in report["source_statuses"] if s["available"] is False]
    pending = "".join(
        '<li>' + esc(s.get("model_id", s["job_id"])) + ' · '
        + esc(", ".join(s.get("planned_case_ids", []))) + ' · '
        + esc(s["controller_status"]) + ' — 아직 결과 없음</li>' for s in waiting)
    markup = (
        '<!doctype html><html lang="ko"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>추론 길이 추가 · 새 데이터</title><style>'
        'body{font:16px/1.6 system-ui;margin:32px auto;max-width:1000px;'
        'padding:0 20px;color:#243144}'
        '.card{border:1px solid #dde5ec;border-radius:16px;padding:22px;margin:20px 0}'
        '.bubble{background:#f1f5fa;padding:18px;border-radius:14px;line-height:1.6}'
        '.answer{font-size:23px;font-weight:650}.answer small{font-size:16px;font-weight:400}'
        '.muted{color:#647388;font-size:13px}a{color:#245ab0}</style>'
        '<h1>추론 길이를 늘리면 답을 마칠 수 있을까?</h1>'
        '<p>원래 4096토큰에서 중단된 발견 문항만, 최대 8192토큰으로 별도 확인</p>'
        + ''.join(cards) + ('<h2>실행·검증 대기</h2><ul>' + pending + '</ul>' if pending else '')
        + '<p>' + esc(LIMIT) + '</p><p>8192는 최대 길이이며, 정답을 내면 그전에 종료합니다. '
        '시간은 처음부터 전체를 새로 생성한 시간으로 모델 로딩·파일 회수는 제외합니다. '
        '검증되지 않은 결과와 미완료 답변은 숫자 0으로 바꾸지 않습니다.</p>'
        '<p><a href="cases.csv">발표용 숫자 CSV</a> · <a href="metrics.json">원문·검증 근거</a> · '
        '<a href="README.md">해석 가이드</a> · <a href="jobs.csv">대기 상태 CSV</a></p></html>'
    )
    files["report.html"] = markup.encode()
    state_stream = io.StringIO(newline="")
    writer = csv.DictWriter(state_stream,
                            fieldnames=("job_id", "model_id", "controller_status", "available"),
                            extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["source_statuses"])
    files["jobs.csv"] = state_stream.getvalue().encode()
    files["README.md"] += (
        "\n새 V2 전용 결과. 원본 family-metadata 감사 실패와 새 scientific FULL 회복 감사는 "
        "구분해서 보존합니다. 실행 예정은 jobs.csv에만 표시하며 정답률 분모에 넣지 않습니다.\n"
        "13과 10처럼 첫 숫자가 같은 답은 첫 토큰 J 점수로 구분할 수 없습니다. "
        "이 리포트는 전체 숫자 답변으로 평가하며 SAE·J 분석 결과가 아닙니다.\n"
    ).encode()
    manifest = {"schema_version": 1, "role": ROLE,
                "files": {name: {"sha256": authority.common.digest(raw), "size_bytes": len(raw)}
                          for name, raw in files.items()},
                "frozen_auditor_source_sha256": AUDITOR_SHA,
                "verified_available_cases": len(rows), "unavailable_jobs": len(waiting),
                "model_generation_calls": 0, "queue_writes": 0}
    files["report_manifest.json"] = authority.encoded(manifest)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = collect(json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes()))
    if args.save:
        directory = args.output.resolve()
        if directory != DEFAULT.resolve():
            raise ValueError("Dedicated_budget_followup_v2_presentation_directory_required")
        directory.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(report).items():
            (directory / name).write_bytes(raw)
    print(json.dumps({"available_cases": len(report["rows"]), "output": str(args.output),
                      "saved": args.save, "model_generation_calls": 0, "queue_writes": 0}))


if __name__ == "__main__":
    main()

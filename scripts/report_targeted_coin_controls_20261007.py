"""Fresh FULL presentation export of the single frozen coin clarification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import append_targeted_multimodel_behavior_20261007 as common  # noqa: E402
from scripts import build_targeted_coin_clean_clarification_20261007 as creator  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.prepare_targeted_reasoning_budget_proposals_20261007 import resolve_run  # noqa: E402
from scripts.render_targeted_causal_presentation_20261007 import esc  # noqa: E402

ASSET_SHA = "ce6a1bada10424230eda834f9b80fb2d8e79eb186653c8dc78d93217fe41f4a1"
BUILDER_SHA = "7995a0360441e424716742419ff1e9f8965d0ea4a7c3019b5922db399523a10f"
PREFIX = "targeted_20261007_coincleanclarifyv1_"
DEFAULT = ROOT / "results/analysis/presentation/2026-10-07/coin_controls"
LIMIT = (
    "원 동전 함정·대조 문항은 그대로 보존한 별도 개발용 실험입니다. "
    "문장 순서만 바꾼 대조가 아니라, 허용 동전을 명확히 적은 표현 변화입니다. "
    "동전 유형 한 계열의 두 금액이며, 두 독립적인 함정 메커니즘이 아닙니다. "
    "짧은 답이 모두 틀려 안정적인 정답 대조로 사용할 수 없었습니다. "
    "SAE 피처 적합·repaired-clean 권한은 0이며, 기존 96문항 성능과 합산하지 않습니다."
)


def verify_asset(root=ROOT):
    root = Path(root)
    if (
        hashlib.sha256((root / creator.ASSET).read_bytes()).hexdigest() != ASSET_SHA
        or hashlib.sha256(Path(creator.__file__).read_bytes()).hexdigest() != BUILDER_SHA
        or (root / creator.ASSET).read_bytes() != creator.encoded(creator.build_asset(root=root))
    ):
        raise ValueError("Single_frozen_clarification_source_and_DP_proof_required")


def read_run(run, *, root=ROOT):
    root = Path(root).resolve()
    run = resolve_run(str(run), root=root)
    verify_asset(root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (
        config["run"]["job"] != common.probe.JOB
        or not config["run"]["name"].startswith(PREFIX)
        or config["probe"]["cohort_path"] != creator.ASSET
        or config["provenance"]["cohort_sha256"] != ASSET_SHA
    ):
        raise ValueError("Exact_single_coin_clarification_run_required")
    audit = common.audit_run(run, root=root)
    if audit["status"] != "verified_complete_multimodel_behavior":
        raise ValueError("Fresh_complete_native_coin_FULL_required")
    values, all_hashes, receipt = verify_full_bundle(run, common.REQUIRED)
    if receipt["archive_sha256"] != audit["archive_sha256"]:
        raise ValueError("Actual_whole_FULL_archive_identity_changed")
    if values["cohort.json"] != creator.build_asset(root=root):
        raise ValueError("Actual_frozen_questions_conditions_changed")
    rows = []
    for row in values["baselines.json"]:
        if row["output_tokens"] != len(row["generated_token_ids"]):
            raise ValueError("Actual_generated_token_count_required")
        rows.append(
            {
                "model_id": row["model_id"],
                "case_id": row["case_id"],
                "correct_answer": row["correct_answer"],
                "designated_foil": row["lure_answer"],
                "enable_thinking": row["enable_thinking"],
                "answer_label": row["answer_label"],
                "valid_complete_answer": row["valid_complete_answer"],
                "actual_final_answer": row["answer"] if row["valid_complete_answer"] else None,
                "parsed_but_incomplete_answer_not_scored": row["answer"]
                if not row["valid_complete_answer"]
                else None,
                "actual_generated_tokens": len(row["generated_token_ids"]),
                "generation_seconds": row["elapsed_seconds"],
                "actual_raw_text": row["raw_text"],
                "prompt_verbatim": row["prompt"],
                "effective_generation_policy": row["effective_generation_policy"],
                "run_directory": run.relative_to(root).as_posix(),
                "archive_sha256": audit["archive_sha256"],
            }
        )
    return rows, {
        "run_directory": run.relative_to(root).as_posix(),
        "audit": audit,
        "FULL_all_member_sha256": all_hashes,
        "FULL_archive_sha256": receipt["archive_sha256"],
    }


def collect(plan, state, *, root=ROOT, reader=read_run):
    root = Path(root).resolve()
    verify_asset(root)
    rows, statuses = [], []
    for entry in plan["jobs"]:
        if not entry["id"].startswith(PREFIX):
            continue
        prior = state.get("jobs", {}).get(entry["id"], {})
        status = {
            "job_id": entry["id"],
            "status": prior.get("status", "not_started"),
            "available": False,
        }
        statuses.append(status)
        if prior.get("fingerprint") != fingerprint(entry):
            status["reason"] = "queue_state_fingerprint_mismatch"
            continue
        if prior.get("status") != "succeeded":
            status["reason"] = "Actual_complete_collected_FULL_required"
            continue
        run = resolve_run(prior["run_dir"], root=root)
        if (root / entry["config"]).read_bytes() != (run / "config.toml").read_bytes():
            raise ValueError("Actual_coin_queue_returned_configuration_changed")
        actual, proof = reader(run, root=root)
        status.update(available=True, proof=proof)
        rows.extend(actual)
    keys = [(r["model_id"], r["case_id"], r["enable_thinking"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("No_repeated_attempt_or_duplicate_coin_row_selection")
    counts = []
    for model in sorted({r["model_id"] for r in rows}):
        own = [r for r in rows if r["model_id"] == model]
        item = {"model_id": model}
        for mode, label in ((False, "OFF"), (True, "ON")):
            subset = [r for r in own if r["enable_thinking"] is mode]
            item[label + "_cases"] = len(subset)
            item[label + "_completed_correct"] = sum(
                r["valid_complete_answer"] and r["answer_label"] == "correct" for r in subset
            )
            item[label + "_truncated"] = sum(r["answer_label"] == "truncated" for r in subset)
        counts.append(item)
    return {
        "schema_version": 1,
        "role": creator.ROLE,
        "rows": rows,
        "models": counts,
        "source_statuses": statuses,
        "new_clean_OFF_correctness_established": False,
        "SAE_feature_fit_performed": False,
        "repaired_clean_authority_created": False,
        "old_rows_or_gates_modified": False,
        "not_poolable_with_original96": True,
        "interpretation_limit": LIMIT,
        "model_generation_calls": 0,
        "queue_writes": 0,
    }


def outputs(report):
    columns = (
        "model_id",
        "case_id",
        "correct_answer",
        "enable_thinking",
        "actual_final_answer",
        "answer_label",
        "valid_complete_answer",
        "actual_generated_tokens",
        "generation_seconds",
        "archive_sha256",
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["rows"])
    table = "".join(
        "<tr><td>"
        + esc(m["model_id"])
        + "</td><td>"
        + f"{m['OFF_completed_correct']}/{m['OFF_cases']}"
        + "</td><td>"
        + f"{m['ON_completed_correct']}/{m['ON_cases']}"
        + "</td><td>"
        + str(m["ON_truncated"])
        + "</td></tr>"
        for m in report["models"]
    )
    fully_negative = (
        len(report["rows"]) == 16
        and len(report["models"]) == 4
        and all(m["OFF_cases"] == 2 and m["OFF_completed_correct"] == 0 for m in report["models"])
    )
    headline = (
        "조건을 명확히 써도, 짧은 답은 모두 오답"
        if fully_negative
        else "동전 대조 문항 · 회수한 완료 결과"
    )
    html = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>동전 대조 문항 검증</title>'
        "<style>body{font:16px/1.6 system-ui;max-width:1000px;margin:32px auto;padding:0 20px;"
        "color:#243144}.bubble{padding:18px;background:#f1f5fa;border-radius:14px;margin:18px 0}"
        "table{border-collapse:collapse;width:100%}th,td{padding:12px;border-bottom:1px solid #ddd;"
        "text-align:left}</style><h1>" + esc(headline) + "</h1>"
        '<div class="bubble">사용 가능한 동전: 1·10·25·50센트. 5센트 사용 금지.<br>'
        "30센트의 최소 개수: 3개 · 55센트의 최소 개수: 4개</div>"
        "<table><tr><th>모델</th><th>추론 없음 · 완료 정답</th><th>추론 있음 · 완료 정답</th>"
        "<th>추론 4096토큰 중단</th></tr>"
        + table
        + "</table><p>"
        + esc(report["interpretation_limit"])
        + "</p><p>중간 추론에서 숫자 3이 나와도, "
        "답변을 끝내지 못했다면 정답으로 집계하지 않습니다. 이 실패는 스티어링의 불가능성을 "
        "뜻하지 않으며, 해당 대조 문항이 피처 비교용 기준으로 부족하다는 뜻입니다.</p>"
        '<p><a href="cases.csv">실제 답·토큰·시간 CSV</a> · '
        '<a href="metrics.json">FULL 검증 근거·원문</a> · '
        '<a href="README.md">해석 요약</a></p></html>'
    )
    readme = (
        "# 동전 대조 문항 검증\n\n" + LIMIT + "\n\n"
        "- 30·55센트는 한 동전 계열의 두 조건입니다.\n"
        "- 원 함정·기존 대조·새 명확화 대조의 기록을 덮어쓰지 않았습니다.\n"
        "- 완료·회수·native FULL 감사를 통과한 행만 포함했습니다.\n"
        "- 중단된 추론의 임시 숫자는 최종 정답이 아닙니다.\n"
        "- 새 repaired-clean 은행이나 SAE 피처 적합은 진행하지 않았습니다.\n"
    )
    files = {
        "metrics.json": common.encoded(report),
        "cases.csv": stream.getvalue().encode(),
        "report.html": html.encode(),
        "README.md": readme.encode(),
    }
    manifest = {
        "exporter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "asset_sha256": ASSET_SHA,
        "creator_source_sha256": BUILDER_SHA,
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        "actual_verified_rows": len(report["rows"]),
        "model_generation_calls": 0,
        "queue_writes": 0,
    }
    return {**files, "report_manifest.json": common.encoded(manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = collect(json.loads(args.queue.read_bytes()), json.loads(args.state.read_bytes()))
    if args.save:
        DEFAULT.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(report).items():
            (DEFAULT / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "actual_rows": len(report["rows"]),
                "models": report["models"],
                "saved": args.save,
                "output": str(DEFAULT),
                "GPU_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()

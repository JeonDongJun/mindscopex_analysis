"""CPU-only presentation export for separately FULL-audited own-layer/J causal runs.

Each run keeps its own model, dtype, layer, source regime and bank. The original
controller status is recorded, never rewritten. A recovered old L55 reference
uses its separate preserved scientific audit, not a fabricated success marker.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import prepare_targeted_j_guided_bank_causal_20261007 as guided  # noqa: E402
from scripts import prepare_targeted_type_bank_layer_causal_20261007 as layer  # noqa: E402
from scripts import report_targeted_type_bank_causal_20261007 as old55  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

KINDS = {layer.science.JOB: "layer_causal", guided.science.JOB: "j_guided"}
NEW_STATUS = "verified_FULL_own_layer_native_BF16_causal_development"
DEFAULT_OUTPUT = "results/analysis/presentation/2026-10-07"
SCRIPT_PATH = "scripts/export_targeted_causal_presentation_20261007.py"
LIMITS = [
    "같은 세차장 계열 4문항 · 독립 문제 4개나 외부 벤치마크가 아님",
    "추론 없이 최대 64토큰 · temperature 0에 해당하는 greedy 생성",
    "원래 가정한 함정답과 실제 관측된 그 외 오답을 구분",
    "무작위 방향 3개는 비교 조건 · 독립 문항 수나 반복 성공 횟수가 아님",
    "BF16 상태가 같은 조건은 같은 물리 상태로 표시 · 별도 실행 횟수와 구분",
    "각 층에서 자기 SAE 후보를 따로 선정 · 특징 번호를 층 사이에서 복사하지 않음",
    "층별 후보·편집 크기가 달라 가장 영향력 큰 층이라는 결론은 내릴 수 없음",
    "미분의 첫 숫자 점수와 실제 최종 숫자 답변을 별도로 표시",
    "원본 재현·파일 검증 통과가 정답 전환이나 일반화 성공을 뜻하지 않음",
]


def workflow_evidence(run_name, run, *, root=ROOT, plan=None, state=None):
    """Read the controller's original state; scientific proof is a different field."""
    if (plan is None) != (state is None):
        raise ValueError("Queue_and_state_must_be_supplied_together")
    if state is None:
        return {
            "original_controller_status": "not_supplied",
            "original_status_modified": False,
            "controller_success_inferred": False,
        }
    entry = next((j for j in plan.get("jobs", []) if j["id"] == run_name), None)
    previous = state.get("jobs", {}).get(run_name)
    if entry is None or not isinstance(previous, dict):
        raise ValueError("Actual_registered_controller_job_required")
    if previous.get("fingerprint") != fingerprint(entry):
        raise ValueError("Original_controller_job_fingerprint_changed")
    if previous.get("run_dir") and old55.resolve_run(previous["run_dir"], root=root) != run:
        raise ValueError("Original_controller_run_directory_changed")
    return {
        "original_controller_status": previous.get("status"),
        "original_controller_error": previous.get("error"),
        "original_status_modified": False,
        "controller_success_inferred": False,
        "source_controller_job_fingerprint": previous["fingerprint"],
    }


def scope_identity(config, asset, kind):
    identity = {
        "kind": kind,
        "model_id": config["model"]["id"],
        "model_revision": config["model"]["revision"],
        "dtype": config["model"]["dtype"],
        "head_phase": "native_BF16",
        "layer_zero_based": asset.get("layer_zero_based", 55),
        "alpha": asset["alpha"],
        "encoder_algorithm": asset["encoder_algorithm"],
        "source_model_regime": asset["source_model_regime"]["key"],
        "source_named_weight_snapshot": asset["source_named_weight_snapshot"],
        "bank_descriptors": [
            {
                "bank_id": b["bank_id"],
                "feature_ids": b["feature_ids"],
                "selection_role": b.get("selection_role", "original_activation_difference"),
                "requested_width_aliases": b.get("requested_widths", []),
            }
            for b in asset["banks"]
        ],
    }
    return {"scope_id": "causal_" + old55.digest(old55.encoded(identity))[:16], **identity}


def presentation_data(audit, config, asset, rows, attempts, *, kind, evidence):
    allowed = {NEW_STATUS} if kind != "old_l55_reference" else {old55.recovery.RECOVERY_STATUS}
    if audit.get("status") not in allowed or any(
        audit.get(key) is not True
        for key in (
            "technical_completed",
            "causal_protocol_gate",
            "identity_passed",
            "source_replay_passed",
            "source_weight_identity_passed",
            "restoration_passed",
            "FULL_all_member_hashes_verified",
        )
    ):
        raise ValueError("Actual_complete_FULL_native_scientific_audit_required")
    if (
        config["model"]["id"] != guided.scanner.MODEL
        or config["model"]["dtype"] != "bfloat16"
        or config["generation"]["do_sample"] is not False
        or config["generation"]["max_new_tokens"] != 64
        or config["generation"]["enable_thinking"] is not False
        or config["generation"]["seeds"] != [42]
    ):
        raise ValueError("Separate_native27B_BF16_OFF64_greedy_scope_required")
    scope = scope_identity(config, asset, kind)
    cases = {c["case_id"]: c for c in asset["cases"]}
    if len(cases) != 4 or {c["pair_id"] for c in cases.values()} != {guided.science.PAIR_ID}:
        raise ValueError("Exact_same_four_transport02_inputs_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("No_posthoc_duplicate_condition_choice")
    expected = {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] in {"completed", "aliased"}
    }
    if set(lookup) != expected or any(
        a["status"] not in {"completed", "aliased", "unavailable"} for a in attempts
    ):
        raise ValueError("Exact_audited_available_alias_unavailable_matrix_required")
    bank_by_arm = (
        guided.science.bank_arms(asset["banks"])
        if kind == "j_guided"
        else layer.science.base.bank_arms(asset["banks"])
    )
    examples, conditions = [], []
    for case in asset["cases"]:
        cid = case["case_id"]
        baseline = lookup[cid, "baseline"]
        examples.append(
            {
                "case_id": cid,
                "condition": case["condition"],
                "condition_ko": old55.CONDITIONS[case["condition"]],
                "question_verbatim": case["question"],
                "prompt_verbatim": case["prompt"],
                "correct_answer": case["correct_answer"],
                "designated_foil": case["lure_answer"],
                "observed_OFF_answer": baseline["answer"],
                "observed_OFF_label": baseline["answer_label"],
                "historical_source_first_head_available": asset["source_OFF_rows"][cid].get(
                    "first_head_logits"
                )
                is not None,
                "J_source_measured_first_head_available": cid
                in asset.get("J_source_baselines", {}),
                "current_baseline_first_head_measured": baseline["first_head_logits"].get(
                    "capture_count"
                )
                == 1,
                "source_h0_sha256": asset["source_h0_sha256"][cid],
            }
        )
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        case, baseline, after = cases[cid], lookup[cid, "baseline"], lookup.get((cid, arm))
        geometry = {} if arm == "baseline" else attempt["control_geometry"]
        bank_arm = guided.science.OPPOSITE if arm == guided.science.MATCHED else arm
        bank = bank_by_arm.get(bank_arm, {})
        actual = after is not None and after["generation_calls"] == 1
        aliased = after is not None and after["generation_calls"] == 0
        if (
            after is not None
            and not (actual or aliased)
            or aliased != (attempt["status"] == "aliased")
        ):
            raise ValueError("Exact_actual_vs_alias_generation_denominator_required")
        conditions.append(
            {
                "scope_id": scope["scope_id"],
                "layer_zero_based": scope["layer_zero_based"],
                "case_id": cid,
                "condition": case["condition"],
                "condition_ko": old55.CONDITIONS[case["condition"]],
                "arm": arm,
                "condition_status": attempt["status"],
                "available": after is not None,
                "actual_new_generation": actual,
                "BF16_identical_state_alias": aliased,
                "alias_of_condition_key": after.get("alias_of_condition_key") if after else None,
                "baseline_answer": baseline["answer"],
                "baseline_label": baseline["answer_label"],
                "correct_answer": case["correct_answer"],
                "designated_foil": case["lure_answer"],
                "after_answer": after["answer"] if after else None,
                "after_label": after["answer_label"] if after else None,
                "after_label_ko": old55.LABELS.get(after["answer_label"]) if after else "분석 제외",
                "after_raw_text": after["raw_text"] if after else None,
                "after_generated_token_ids": after["generated_token_ids"] if after else None,
                "nominal_feature_count": len(bank.get("feature_ids", [])),
                "active_positive_features": len(geometry.get("active_features", []))
                if arm != guided.science.MATCHED
                else None,
                "actual_edit_l2": after["actual_edit_l2"] if after else None,
                "target_edit_l2": geometry.get("target_l2"),
                "norm_relative_gap": geometry.get("relative_gap"),
                "BF16_state_noop": after["actual_edit_l2"] == 0.0 if after else None,
                "matching_reference_arm": geometry.get("target_arm"),
                "whole_answer_changed": baseline["generated_token_ids"]
                != after["generated_token_ids"]
                if after
                else None,
                "OTHER_to_correct": baseline["answer_label"] == "other"
                and after is not None
                and after["answer_label"] == "correct",
                "designated_foil_to_correct": baseline["answer_label"] == "lure"
                and after is not None
                and after["answer_label"] == "correct",
                "correct_to_noncorrect": baseline["answer_label"] == "correct"
                and after is not None
                and after["answer_label"] != "correct",
                "source_h0_sha256": baseline["h0_sha256"],
                "post_sha256": after["observed_post_sha256"] if after else None,
                "delta_sha256": after["actual_delta_sha256"] if after else None,
                "first_head_input_sha256": after["first_head_input_sha256"] if after else None,
                "first_head_logits": after["first_head_logits"] if after else None,
                "first_head_metric": (
                    "correct_first_token_vs_designated_foil_first_token_not_OTHER10"
                ),
            }
        )
    groups = defaultdict(list)
    for row in conditions:
        if row["available"]:
            groups[row["case_id"], row["source_h0_sha256"], row["post_sha256"]].append(row)
    physical = []
    for (cid, h0, post), group in sorted(groups.items()):
        if len({r["delta_sha256"] for r in group}) != 1:
            raise ValueError("Identical_physical_state_delta_proof_required")
        outputs = {(r["after_raw_text"], tuple(r["after_generated_token_ids"])) for r in group}
        if len(outputs) != 1:
            raise ValueError("Identical_greedy_state_must_have_same_audited_output")
        physical.append(
            {
                "case_id": cid,
                "h0_sha256": h0,
                "post_sha256": post,
                "arms": [r["arm"] for r in group],
                "physical_states": 1,
                "actual_generations": sum(r["actual_new_generation"] for r in group),
                "alias_slots": sum(r["BF16_identical_state_alias"] for r in group),
                "BF16_state_noop": group[0]["BF16_state_noop"],
            }
        )
    by_arm = []
    for arm in dict.fromkeys(a["arm"] for a in attempts):
        own = [r for r in conditions if r["arm"] == arm]
        trap = next(r for r in own if r["condition"] == "trap")
        safety = [r for r in own if r["condition"] != "trap"]
        by_arm.append(
            {
                "arm": arm,
                "unique_cases_planned": len(own),
                "available_cases": sum(r["available"] for r in own),
                "actual_generations": sum(r["actual_new_generation"] for r in own),
                "aliases": sum(r["BF16_identical_state_alias"] for r in own),
                "unavailable": sum(not r["available"] for r in own),
                "trap_baseline_answer": trap["baseline_answer"],
                "trap_after_answer": trap["after_answer"],
                "trap_correct": trap["after_label"] == "correct" if trap["available"] else None,
                "OTHER_to_correct": trap["OTHER_to_correct"],
                "designated_foil_to_correct": trap["designated_foil_to_correct"],
                "clean_and_CF_available": sum(r["available"] for r in safety),
                "clean_and_CF_correct": sum(r["after_label"] == "correct" for r in safety),
                "correct_to_noncorrect": sum(r["correct_to_noncorrect"] for r in safety),
                "hypothesis_success_on_this_known_family": trap["after_label"] == "correct"
                and all(r["after_label"] == "correct" for r in safety),
            }
        )
    counts = {
        "unique_inputs": 4,
        "known_semantic_families": 1,
        "condition_slots": len(attempts),
        "actual_native_generations": sum(r["actual_new_generation"] for r in conditions),
        "aliases_not_new_generations": sum(r["BF16_identical_state_alias"] for r in conditions),
        "unavailable_conditions": sum(not r["available"] for r in conditions),
        "unique_physical_states": len(physical),
        "nonbaseline_BF16_noop_slots": sum(
            r["BF16_state_noop"] is True and r["arm"] != "baseline" for r in conditions
        ),
    }
    summary_generation_count = audit["n_generated_conditions"]
    if counts["actual_native_generations"] != summary_generation_count:
        raise ValueError("Audited_generation_count_changed_before_presentation")
    selection = None
    if kind == "j_guided":
        if not asset.get("J_source", {}).get("archive_sha256"):
            raise ValueError("FULL_gradient_source_archive_identity_required_for_export")
        selection = {
            "original_activation_candidates": 24,
            "derivative_helpful_sign_candidates": 15,
            "derivative_opposite_sign_candidates": 9,
            "selection_role": asset["selection_role"],
            "original_activation_banks_unchanged": True,
            "selection_source_archive_sha256": asset["J_source"]["archive_sha256"],
            "local_selection_endpoint": asset["selection_receipt"]["endpoint"],
            "whole_answer_probability_used_for_selection": False,
        }
    return {
        "schema_version": 1,
        "role": "separate_FULL_audited_native_causal_presentation",
        "kind": kind,
        "scope": scope,
        "run_name": audit["run_name"],
        "source_archive_sha256": audit["archive_sha256"],
        "FULL_verified": True,
        "technical_protocol_completed": True,
        "hypothesis_success_not_inferred_from_technical_completion": True,
        "different_model_dtype_layer_or_bank_results_pooled": False,
        "slide_title": "미분 방향을 더한 SAE 후보 비교"
        if kind == "j_guided"
        else f"SAE 후보 개입 · {scope['layer_zero_based']}층",
        "slide_subtitle": "실제 숫자 답변 · 함정 교정과 대조 문항 유지의 별도 확인",
        "counts": counts,
        "arm_summary": by_arm,
        "examples": examples,
        "condition_rows": conditions,
        "physical_state_groups": physical,
        "J_guided_selection": selection,
        "evidence": evidence,
        "presentation_limits": LIMITS,
        "followup_policy": {
            "new_experiment_launched": False,
            "if_J_helpful_rescues_and_all_safety_preserved": (
                "고정한 15개 후보로 미사용 가족·일반 계산 평가. 현재 한 가족의 발견 결과와 분리."
            ),
            "if_J_sign_edits_change_output_but_do_not_rescue": (
                "새 DISC 강도 연구를 별도 사전 고정한 뒤 검토. 기존 alpha1.25 결과는 보존."
            ),
            "if_no_candidate_bank_rescues": (
                "전체 잔차 상태의 짝 문항 교환을 별도 진단. "
                "정답을 아는 donor 양성 대조군이지 배포용 steering 아님."
            ),
            "root_review_required_before_new_GPU_or_queue": True,
        },
    }


def recheck_export_members(run, names):
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    by_name = {row["name"]: row for row in manifest["files"]}
    for name in names:
        raw = (run / "artifacts" / name).read_bytes()
        info = by_name[name]
        if old55.digest(raw) != info["sha256"] or len(raw) != info["size"]:
            raise ValueError("FULL_presentation_source_changed_after_scientific_audit")
    return by_name


def read_new(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = old55.resolve_run(str(run_dir), root=root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    kind = KINDS.get(config["run"]["job"])
    if kind is None:
        raise ValueError("Own_layer_or_J_guided_native_auditor_required_not_generic_report")
    auditor = guided if kind == "j_guided" else layer
    audit = auditor.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    names = ("original_cohort.json", "response_ledger.json", "attempt_ledger.json", "runtime.json")
    inventory = recheck_export_members(run, names)
    asset, rows, attempts, runtime = (
        json.loads((run / "artifacts" / name).read_bytes()) for name in names
    )
    workflow = workflow_evidence(audit["run_name"], run, root=root, plan=plan, state=state)
    evidence = {
        "run_directory": run.relative_to(root).as_posix(),
        "native_auditor_path": Path(auditor.__file__).resolve().relative_to(ROOT).as_posix(),
        "native_auditor_sha256": old55.protocol.scanner.file_sha(Path(auditor.__file__)),
        "native_auditor_called_again_on_actual_FULL": True,
        "archive_sha256": audit["archive_sha256"],
        "source_zip_sha256": old55.protocol.scanner.file_sha(run / "source.zip"),
        "all_actual_member_receipts": inventory,
        "source_code_sha256": asset["source_code_sha256"],
        "original_controller": workflow,
        "new_model_generation_calls": 0,
        "source_weight_identity_passed": runtime["source_weight_identity_passed"],
        "all_named_parameter_snapshot": runtime["loaded_initial_weight_snapshot"],
        "source_head_not_fabricated": True,
    }
    return presentation_data(audit, config, asset, rows, attempts, kind=kind, evidence=evidence)


def read_old55_reference(run_dir, *, root=ROOT, plan=None, state=None):
    item = old55.read_verified_run(run_dir, root=root)
    audit, asset, config = item["analysis"], item["asset"], item["config"]
    if audit["status"] != old55.recovery.RECOVERY_STATUS:
        raise ValueError("Explicit_separate_corrected_old55_scientific_reference_required")
    run = old55.resolve_run(str(run_dir), root=root)
    evidence = {
        **item["evidence"],
        "original_controller": workflow_evidence(
            audit["run_name"], run, root=root, plan=plan, state=state
        ),
        "native_auditor_called_again_on_actual_FULL": False,
        "scientific_tensor_audit": "preserved_separate_corrected_FULL_reference",
        "reference_only_not_pooled_with_new_conditions": True,
        "new_model_generation_calls": 0,
        "original_failed_status_preserved": True,
    }
    return presentation_data(
        audit,
        config,
        asset,
        item["rows"],
        item["attempts"],
        kind="old_l55_reference",
        evidence=evidence,
    )


def table_bytes(rows):
    fields = list(rows[0]) if rows else ["case_id", "arm", "condition_status"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(
        [
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            }
            for row in rows
        ]
    )
    return stream.getvalue().encode()


def save_export(data, *, root=ROOT, output_root=DEFAULT_OUTPUT):
    root = Path(root).resolve()
    destination = Path(output_root)
    destination = (destination if destination.is_absolute() else root / destination).resolve()
    if not destination.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_directory_required")
    directory = destination / ("j_guided" if data["kind"] == "j_guided" else "layer_causal")
    raw = old55.encoded(data)
    prefix = (
        data["kind"]
        + "_"
        + data["run_name"]
        + "_"
        + data["source_archive_sha256"][:12]
        + "_"
        + old55.digest(raw)[:12]
    )
    outputs = {
        prefix + ".json": raw,
        prefix + "_answers.tsv": table_bytes(data["condition_rows"]),
        prefix + "_summary.tsv": table_bytes(data["arm_summary"]),
        prefix + "_examples.tsv": table_bytes(data["examples"]),
    }
    for name, value in outputs.items():
        save_fixed(directory / name, value)
    return [str(directory / name) for name in outputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", default=[])
    parser.add_argument("--old55-reference", type=Path)
    parser.add_argument("--checkpoint", action="append", default=[], help="LAYER=local_path")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.run_dir and args.old55_reference is None:
        parser.error("At least one actual FULL run or explicit old55 reference is required")
    checkpoints = {}
    for value in args.checkpoint:
        key, sep, path = value.partition("=")
        if not sep or int(key) in checkpoints:
            parser.error("Unique LAYER=local_path required")
        checkpoints[int(key)] = path
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    reports, saved = [], []
    for run_dir in args.run_dir:
        run = old55.resolve_run(run_dir)
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
        report = read_new(
            run,
            checkpoint=checkpoints.get(config["probe"]["layer_zero_based"]),
            plan=plan,
            state=state,
        )
        reports.append(report)
    if args.old55_reference is not None:
        reports.append(read_old55_reference(args.old55_reference, plan=plan, state=state))
    if args.save:
        for report in reports:
            saved.extend(save_export(report, output_root=args.output_root))
    print(
        json.dumps({"reports": reports, "saved_paths": saved}, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main()

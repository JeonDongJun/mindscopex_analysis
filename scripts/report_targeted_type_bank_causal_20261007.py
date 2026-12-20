"""CPU-only presentation export of already FULL-audited native L55 bank runs.

No model/SAE loading, tensor re-encoding, queue mutation or Colab operations.
Computed, uncollected and scientifically unverified runs never enter results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import sys
import tempfile
import tomllib
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_type_bank_causal as science  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import fingerprint  # noqa: E402
from scripts import audit_targeted_type_bank_missing_done_20261007 as recovery  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as protocol  # noqa: E402

EXPORTER = "targeted_type_bank_causal_presentation_v1"
OUT = "results/analysis/presentation/2026-10-07/type_bank"
AUDIT_STATUS = "verified_FULL_native_BF16_type_bank_causal_development"
LABELS = {
    "correct": "정답",
    "lure": "지정 오답",
    "other": "그 외 오답",
    "invalid": "형식 오류",
    "truncated": "길이 제한",
}
CONDITIONS = {
    "trap": "함정 문항",
    "clean": "같은 사실 · 전제 강조",
    "counterfactual": "전제 변경",
    "counterfactual_1": "전제 변경 1",
    "counterfactual_2": "전제 변경 2",
    "numeric_control": "일반 계산",
}
LIMIT = (
    "합성 개발 문항의 탐색 결과. 같은 계열의 함정·대조·전제 변경 문항이며 "
    "독립 외부 벤치마크가 아님. 발견용 문항에서 특징 묶음을 선정했고, "
    "각 조건은 추론 없이 최대 64토큰으로 한 번 생성. 샘플링 없음. "
    "K8/K24는 활성 차이로 고른 묶음이지, 의미가 검증된 직관 특징이나 최소 특징 집합이 아님. "
    "55층 한 지점의 개입이며 영향력이 가장 큰 층이라는 증거가 아님. "
    "RD3은 세 무작위 방향의 비교 조건이지 세 번의 독립 재현이 아님. "
    "물리 변화가 같은 조건은 하나의 상태로 묶어 표시. "
    "미실행·미회수·과학적 감사 미통과는 결과에서 제외하되 실행 현황에는 남김. "
    "DONE 출력 누락을 별도 전체 감사로 복구한 경우 원 실패 이력도 함께 표시."
)


def load(path):
    return json.loads(Path(path).read_bytes())


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def resolve_run(value, *, root=ROOT):
    """Normalize the known repo's Windows/WSL paths, never broaden the workspace."""
    if type(value) is not str or not value:
        raise ValueError("Actual_local_run_directory_required")
    root = Path(root).resolve()
    normalized = value.replace("\\", "/")
    for prefix in ("/mnt/d/dev/colab/", "D:/dev/colab/", "d:/dev/colab/"):
        if normalized.startswith(prefix):
            normalized = str(root / normalized.removeprefix(prefix))
            break
    supplied = Path(normalized)
    run = (supplied if supplied.is_absolute() else root / supplied).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Scoped_repository_result_run_required")
    return run


def read_verified_run(run_dir, *, root=ROOT):
    """Rehash FULL + source DNA; preserve the completed scientific tensor audit."""
    root = Path(root).resolve()
    run = resolve_run(str(run_dir), root=root)
    is_recovery = not (run / "analysis.json").is_file()
    analysis_file = recovery.OUTPUT if is_recovery else "analysis.json"
    analysis_raw = (run / analysis_file).read_bytes()
    analysis = json.loads(analysis_raw)
    config_raw = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_raw.decode("utf8"))
    expected_status = recovery.RECOVERY_STATUS if is_recovery else AUDIT_STATUS
    if config["run"]["job"] != science.JOB or analysis.get("status") != expected_status:
        raise ValueError("Previously_scientifically_verified_native_L55_bank_run_required")
    for field in (
        "FULL_all_member_hashes_verified",
        "causal_protocol_gate",
        "technical_completed",
        "identity_passed",
        "source_replay_passed",
        "source_weight_identity_passed",
        "restoration_passed",
    ):
        if analysis.get(field) is not True:
            raise ValueError("All_previous_scientific_gates_required")
    if is_recovery:
        values, hashes, receipt = recovery.verify_missing_marker_bundle(run, protocol.REQUIRED)
        proof = analysis.get("recovery", {})
        if (
            proof.get("id") != recovery.RECOVERY_ID
            or proof.get("original_status_remains") != "failed"
            or proof.get("original_error") != "analysis returned 1"
            or proof.get("original_done_marker_seen") is not False
            or proof.get("original_files_and_failed_state_modified") is not False
            or proof.get("GPU_calls") != 0
            or proof.get("queue_writes") != 0
            or proof.get("scientific_body_AST_identical_except_two_explicit_interface_bindings")
            is not True
            or proof.get("recovery_auditor_sha256")
            != protocol.scanner.file_sha(Path(recovery.__file__))
            or proof.get("recovery_auditor_path")
            != Path(recovery.__file__).resolve().relative_to(root).as_posix()
            or not typed_equal(proof.get("whole_FULL_member_sha256"), hashes)
        ):
            raise ValueError("Explicit_completed_recovery_audit_proof_required")
        for name, sha in proof["original_receipt_files_sha256"].items():
            if (
                name
                not in {
                    "exec_status.json",
                    "collection_receipt.json",
                    "collection_status.json",
                    "config.toml",
                    "source.zip",
                    "artifacts.zip",
                }
                or protocol.scanner.file_sha(run / name) != sha
            ):
                raise ValueError("Recovery_original_failed_evidence_changed")
        required_original_evidence = {
            "exec_status.json",
            "collection_receipt.json",
            "collection_status.json",
            "config.toml",
            "source.zip",
            "artifacts.zip",
        }
        if set(proof["original_receipt_files_sha256"]) != required_original_evidence:
            raise ValueError("Recovery_all_original_failed_evidence_required")
        expected_dependencies = {
            *protocol.SOURCE_CLOSURE,
            "scripts/append_targeted_multimodel_behavior_20261007.py",
            "scripts/append_greedy_strength_precision_curve_20261006.py",
            "scripts/append_greedy_cat_norm_diagnostic_20261006.py",
        }
        if set(proof.get("audit_dependency_source_sha256", {})) != expected_dependencies:
            raise ValueError("Recovery_all_scientific_auditor_dependencies_required")
        for path, sha in proof["audit_dependency_source_sha256"].items():
            if protocol.scanner.file_sha(root / path) != sha:
                raise ValueError("Recovery_scientific_auditor_dependency_changed")
        recovery.assert_unmodified_scientific_body()
    else:
        values, hashes, receipt = protocol.verify_full_bundle(run, protocol.REQUIRED)
    if (
        receipt.get("scope") != "full"
        or analysis.get("archive_sha256") != receipt.get("archive_sha256")
        or analysis.get("run_name") != config["run"]["name"]
        or analysis.get("run_directory") != run.relative_to(root).as_posix()
    ):
        raise ValueError("Exact_FULL_scientific_audit_receipt_required")
    asset, _anchors = protocol.load_inputs(config, root=root)
    if (
        not typed_equal(asset, values["original_cohort.json"])
        or not typed_equal(asset["cases"], values["case_metadata.json"])
        or not typed_equal(config, values["config_snapshot.json"])
        or analysis.get("bundle_id") != asset["bundle_id"]
    ):
        raise ValueError("Original_frozen_causal_protocol_or_input_identity_changed")
    for key, value in values["summary.json"].items():
        if not typed_equal(analysis.get(key), value):
            raise ValueError("Previously_audited_summary_changed")
    source_raw = (run / "source.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(source_raw)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("Exact_source_ZIP_inventory_and_CRC_required")
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if archive.read(path) != (root / path).read_bytes():
                raise ValueError("Previously_audited_submitted_source_DNA_changed")
    rows = values["response_ledger.json"]
    attempts = values["attempt_ledger.json"]
    validate_condition_matrix(asset, rows, attempts)
    recounted = science.evaluate(
        rows,
        attempts,
        asset,
        completed=True,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if not typed_equal(recounted, values["summary.json"]):
        raise ValueError("Actual_presentation_denominator_recount_changed")
    for name, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Actual_baseline_and_intervention_inventory_changed")
    evidence = {
        "run_directory": run.relative_to(root).as_posix(),
        "archive_sha256": receipt["archive_sha256"],
        "source_zip_sha256": digest(source_raw),
        "analysis_sha256": digest(analysis_raw),
        "config_sha256": digest(config_raw),
        "collection_receipt_sha256": protocol.scanner.file_sha(run / "collection_receipt.json"),
        "FULL_all_members_verified_again": True,
        "scientific_tensor_audit": "previous_verified_FULL_audit_preserved_not_recomputed",
        "artifact_sha256": hashes,
        "scientific_status": expected_status,
        "scientific_audit_file": analysis_file,
        "missing_DONE_audit_recovery": is_recovery,
        "original_failed_history_retained": is_recovery,
    }
    return {
        "config": config,
        "asset": asset,
        "rows": rows,
        "attempts": attempts,
        "analysis": analysis,
        "evidence": evidence,
    }


def validate_condition_matrix(asset, rows, attempts):
    expected = science.planned_attempts(asset["cases"], asset["banks"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [(a["case_id"], a["arm"]) for a in expected]:
        raise ValueError("Exact_prespecified_presentation_matrix_required")
    keys = [(r["case_id"], r["arm"]) for r in rows]
    required = {(a["case_id"], a["arm"]) for a in attempts if a["status"] == "completed"}
    if len(keys) != len(set(keys)) or set(keys) != required:
        raise ValueError("Actual_once_per_available_condition_required")
    lookup = {c["case_id"]: c for c in asset["cases"]}
    if len(lookup) != len(asset["cases"]):
        raise ValueError("Unique_prespecified_inputs_required")
    for attempt in attempts:
        if attempt["status"] not in {"completed", "unavailable"}:
            raise ValueError("Only_FULL_completed_or_unavailable_slots_allowed")
        if attempt["arm"] == "baseline" and attempt["status"] != "completed":
            raise ValueError("Each_actual_baseline_required")
        if attempt["arm"] != "baseline":
            available = attempt["control_geometry"]["available"]
            if type(available) is not bool or (attempt["status"] == "completed") is not available:
                raise ValueError("Typed_availability_status_required")
    for row in rows:
        case = lookup[row["case_id"]]
        if (
            row.get("enable_thinking") is not False
            or row.get("generation_calls") != 1
            or row.get("generation_reused_noop") is not False
            or row.get("phase") not in (None, "native_BF16")
            or row.get("model_id") != science.MODEL
            or row.get("answer_label") not in LABELS
            or row.get("condition_key") != row["case_id"] + ":" + row["arm"]
        ):
            raise ValueError("Native_BF16_once_per_condition_without_phase_mixing_required")
        for field in (
            "condition",
            "split",
            "semantic_group",
            "pair_id",
            "primary_type",
            "prompt",
            "correct_answer",
            "lure_answer",
        ):
            if not typed_equal(row.get(field), case[field]):
                raise ValueError("Actual_case_or_label_identity_changed")
        if type(row.get("valid_complete_answer")) is not bool:
            raise ValueError("Typed_answer_validity_required")
        if row["answer_label"] == "correct" and row["valid_complete_answer"] is not True:
            raise ValueError("Invalid_output_cannot_be_counted_as_correct")


def collect(plan, state, *, root=ROOT):
    """State-selected verified run or explicit known recovery; no rerun selection."""
    jobs = plan.get("jobs")
    states = state.get("jobs")
    if type(jobs) is not list or type(states) is not dict:
        raise ValueError("Actual_queue_and_state_required")
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Unique_queue_job_IDs_required")
    items, execution = [], []
    for entry in jobs:
        if not entry["id"].startswith(science.PREFIX):
            continue
        config = tomllib.loads((Path(root) / entry["config"]).read_text(encoding="utf8"))
        if config["run"]["job"] != science.JOB:
            continue  # Other layer/strength protocols need their own report scope.
        prior = states.get(entry["id"], {})
        status = prior.get("status", "pending")
        record = {
            "job_id": entry["id"],
            "status": status,
            "planned_unique_inputs": entry.get("expected_unique_inputs"),
            "planned_condition_slots": entry.get("expected_condition_slots"),
            "included_in_results": False,
            "reason": "not_succeeded_and_FULL_audited",
        }
        if prior and prior.get("fingerprint") != fingerprint(entry):
            record["reason"] = "queue_state_fingerprint_mismatch"
        elif (
            status == "succeeded"
            or (
                status == "failed"
                and entry["id"] == recovery.KNOWN_RUN_NAME
                and prior.get("error") == "analysis returned 1"
            )
        ) and prior.get("run_dir"):
            try:
                item = read_verified_run(prior["run_dir"], root=root)
                if (
                    not typed_equal(config, item["config"])
                    or item["config"]["run"]["name"] != entry["id"]
                ):
                    raise ValueError("Actual_completed_queue_job_identity_changed")
                if entry.get("expected_unique_inputs") != len(item["asset"]["cases"]) or entry.get(
                    "expected_condition_slots"
                ) != len(item["attempts"]):
                    raise ValueError("Registered_prespecified_denominator_changed")
                record.update(
                    included_in_results=True,
                    reason="verified_FULL_scientific_audit",
                    run_directory=item["evidence"]["run_directory"],
                    archive_sha256=item["evidence"]["archive_sha256"],
                )
                if item["evidence"]["missing_DONE_audit_recovery"]:
                    if status != "failed":
                        raise ValueError("Original_failed_history_must_remain_in_controller")
                    record.update(
                        status="failed_original__separate_FULL_audit_recovered",
                        reason="explicit_FULL_scientific_recovery_not_GPU_rerun",
                    )
                items.append(item)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
                record.update(
                    reason="excluded_FULL_or_scientific_verification_failed",
                    error_code=type(error).__name__,
                )
        execution.append(record)
    return items, execution


def scope_identity(item):
    """Never merge a stage, head phase, bank, source regime or alpha."""
    a, c = item["asset"], item["config"]
    value = {
        "source_bundle_id": a["bundle_id"],
        "stage": a["stage"],
        "model_id": c["model"]["id"],
        "model_revision": c["model"]["revision"],
        "head_phase": "native_BF16",
        "layer_zero_based": 55,
        "alpha": a["alpha"],
        "encoder_algorithm": a["encoder_algorithm"],
        "source_regime": a["source_model_regime"]["key"],
        "banks": [
            {k: b[k] for k in ("bank_id", "feature_ids", "requested_widths")} for b in a["banks"]
        ],
    }
    return "scope_" + digest(encoded(value))[:16], value


def physically_unique(rows, scope_id):
    """Same input + same h0 + same realized post is one physical state, not N trials."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["case_id"], row["h0_sha256"], row["observed_post_sha256"]].append(row)
    result = []
    for (cid, h0, post), own in sorted(groups.items()):
        arms = sorted(r["arm"] for r in own)
        norms = {r["actual_edit_l2"] for r in own}
        if len(norms) != 1 or len({r["actual_delta_sha256"] for r in own}) != 1:
            raise ValueError("Identical_physical_state_requires_identical_delta_receipt")
        outputs = {
            digest(encoded([r["raw_text"], r["generated_token_ids"], r["answer_label"]]))
            for r in own
        }
        roles = sorted(
            {
                "random_direction"
                if arm.startswith("RD_")
                else "feature_bank"
                if arm.startswith("K")
                else arm
                for arm in arms
            }
        )
        result.append(
            {
                "scope_id": scope_id,
                "case_id": cid,
                "physical_group_id": digest(encoded([scope_id, cid, h0, post]))[:20],
                "h0_sha256": h0,
                "post_sha256": post,
                "actual_edit_l2": own[0]["actual_edit_l2"],
                "arms": arms,
                "roles": roles,
                "generated_condition_slots": len(own),
                "unique_physical_states": 1,
                "is_zero_edit": own[0]["actual_edit_l2"] == 0.0,
                "has_RD_and_bank_alias": "random_direction" in roles and "feature_bank" in roles,
                "outputs_agree": len(outputs) == 1,
                "distinct_observed_outputs": len(outputs),
                "answers": sorted({r["answer"] for r in own}),
                "independent_replication_claim": False,
            }
        )
    return result


def assemble(items, execution):
    scopes = {}
    for item in items:
        sid, identity = scope_identity(item)
        a = item["asset"]
        scope = scopes.setdefault(
            sid,
            {
                "scope_id": sid,
                **identity,
                "bank_scope": a["bank_scope"],
                "primary_type": a["primary_type"],
                "behavior_gate": a["behavior_gate"],
                "cases": [],
                "rows": [],
                "attempts": [],
                "source_evidence": [],
                "bank_descriptors": a["banks"],
                "source_runs": a["source_runs"],
            },
        )
        if {c["case_id"] for c in scope["cases"]} & {c["case_id"] for c in a["cases"]}:
            raise ValueError("Duplicate_input_replay_within_same_scope_no_posthoc_choice")
        scope["cases"].extend(a["cases"])
        scope["rows"].extend(item["rows"])
        scope["attempts"].extend(item["attempts"])
        scope["source_evidence"].append(item["evidence"])
    counts, examples, physical, summaries = [], [], [], []
    for sid, scope in sorted(scopes.items()):
        cases = {c["case_id"]: c for c in scope["cases"]}
        lookup = {(r["case_id"], r["arm"]): r for r in scope["rows"]}
        descriptors = science.bank_arms(scope["bank_descriptors"])
        prefix = {
            key: scope[key]
            for key in (
                "scope_id",
                "source_bundle_id",
                "stage",
                "model_id",
                "model_revision",
                "head_phase",
                "layer_zero_based",
                "alpha",
                "bank_scope",
                "primary_type",
                "behavior_gate",
            )
        }
        for attempt in scope["attempts"]:
            cid, arm = attempt["case_id"], attempt["arm"]
            case, baseline, after = cases[cid], lookup[cid, "baseline"], lookup.get((cid, arm))
            geometry = {} if arm == "baseline" else attempt["control_geometry"]
            bank = descriptors.get(arm, {})
            examples.append(
                {
                    **prefix,
                    "case_id": cid,
                    "pair_id": case["pair_id"],
                    "semantic_group": case["semantic_group"],
                    "split": case["split"],
                    "condition": case["condition"],
                    "condition_korean": CONDITIONS[case["condition"]],
                    "question": case.get("question", case["prompt"]),
                    "prompt": case["prompt"],
                    "correct_answer": case["correct_answer"],
                    "designated_foil": case["lure_answer"],
                    "arm": arm,
                    "status": attempt["status"],
                    "available": after is not None,
                    "before_answer": baseline["answer"],
                    "before_raw": baseline["raw_text"],
                    "before_label": baseline["answer_label"],
                    "before_generated_token_ids": baseline["generated_token_ids"],
                    "after_answer": after["answer"] if after is not None else None,
                    "after_raw": after["raw_text"] if after is not None else None,
                    "after_label": after["answer_label"] if after is not None else None,
                    "after_generated_token_ids": after["generated_token_ids"]
                    if after is not None
                    else None,
                    "requested_width_aliases": bank.get("requested_widths", []),
                    "nominal_feature_ids": bank.get("feature_ids", []),
                    "nominal_feature_count": bank.get("actual_width", 0),
                    "active_feature_count": len(geometry.get("active_features", [])),
                    "actual_edit_l2": after["actual_edit_l2"] if after is not None else None,
                    "target_edit_l2": geometry.get("target_l2"),
                    "zero_edit": after["actual_edit_l2"] == 0.0 if after is not None else None,
                    "unavailable_reason": geometry.get("reason") if after is None else None,
                    "post_sha256": after["observed_post_sha256"] if after is not None else None,
                    "rescued_OTHER": baseline["answer_label"] == "other"
                    and after is not None
                    and after["answer_label"] == "correct",
                    "rescued_designated_foil": baseline["answer_label"] == "lure"
                    and after is not None
                    and after["answer_label"] == "correct",
                    "correct_to_noncorrect": baseline["answer_label"] == "correct"
                    and after is not None
                    and after["answer_label"] != "correct",
                    "output_changed": after is not None
                    and baseline["generated_token_ids"] != after["generated_token_ids"],
                }
            )
        arm_order = list(dict.fromkeys(a["arm"] for a in scope["attempts"]))
        for arm in arm_order:
            own = [e for e in examples if e["scope_id"] == sid and e["arm"] == arm]
            for condition in ["all", *sorted({c["condition"] for c in scope["cases"]})]:
                selected = (
                    own if condition == "all" else [e for e in own if e["condition"] == condition]
                )
                labels = Counter(e["after_label"] for e in selected if e["available"])
                counts.append(
                    {
                        **prefix,
                        "arm": arm,
                        "condition": condition,
                        "planned_inputs": len(selected),
                        "available_inputs": sum(e["available"] for e in selected),
                        "unavailable_inputs": sum(not e["available"] for e in selected),
                        "correct": labels["correct"],
                        "designated_foil": labels["lure"],
                        "OTHER": labels["other"],
                        "invalid": labels["invalid"],
                        "truncated": labels["truncated"],
                        "baseline_correct": sum(e["before_label"] == "correct" for e in selected),
                        "OTHER_to_correct": sum(e["rescued_OTHER"] for e in selected),
                        "designated_foil_to_correct": sum(
                            e["rescued_designated_foil"] for e in selected
                        ),
                        "correct_to_noncorrect": sum(e["correct_to_noncorrect"] for e in selected),
                        "zero_edit_inputs": sum(e["zero_edit"] is True for e in selected),
                        "requested_width_aliases": descriptors.get(arm, {}).get(
                            "requested_widths", []
                        ),
                        "independent_replicates": None,
                    }
                )
        unique = physically_unique(scope["rows"], sid)
        physical.extend(unique)
        families = sorted(
            {c["semantic_group"] for c in scope["cases"] if c["primary_type"] != "numeric_control"}
        )
        source_cases = sum(r["n_cases"] for r in scope["source_runs"])
        summaries.append(
            {
                **prefix,
                "unique_inputs": len(cases),
                "semantic_lineages": families,
                "semantic_lineage_count": len(families),
                "paired_inputs": len(
                    {c["pair_id"] for c in scope["cases"] if c["condition"] == "trap"}
                ),
                "planned_condition_slots": len(scope["attempts"]),
                "available_condition_slots": len(scope["rows"]),
                "unavailable_condition_slots": sum(
                    a["status"] == "unavailable" for a in scope["attempts"]
                ),
                "unique_recipient_physical_states": len(unique),
                "unique_nonzero_RD_states": sum(
                    "random_direction" in u["roles"] and not u["is_zero_edit"] for u in unique
                ),
                "RD_states_aliased_with_feature_bank": sum(
                    u["has_RD_and_bank_alias"] for u in unique
                ),
                "source_behavior_inputs_FULL_verified": source_cases,
                "source_FULL_does_not_mean_whole_dataset_complete": True,
                "source_evidence": scope["source_evidence"],
                "bank_descriptors": scope["bank_descriptors"],
                "generic_intuition_feature_claim": False,
            }
        )
    return {
        "exporter": EXPORTER,
        "scopes": summaries,
        "condition_counts": counts,
        "case_examples": examples,
        "physical_equivalence": physical,
        "execution_status": execution,
        "verified_run_count": len(items),
        "interpretation_limit": LIMIT,
    }


def html_report(metrics):
    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>유형별 SAE 특징 묶음 — 실제 개입 결과</title>",
        "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;"
        "margin:36px auto;padding:0 20px;color:#172130}"
        "table{border-collapse:collapse;width:100%;margin:20px 0}"
        "th,td{border-bottom:1px solid #d9dee5;padding:10px;text-align:left}"
        ".question{background:#f3f5f8;border-left:4px solid #52647b;"
        "padding:18px;border-radius:10px}"
        ".note{color:#5f6975;font-size:14px}.correct{color:#167144;font-weight:700}.other{color:#a14027}"
        "h1{font-size:28px}h2{font-size:23px;margin-top:32px}code{overflow-wrap:anywhere}"
        "@media print{body{margin:0;max-width:none}section{break-inside:avoid}"
        "details{display:block}}</style>",
        "<h1>유형별 SAE 특징 묶음 · 실제 개입 결과</h1>",
        "<p class='note'>" + html.escape(LIMIT) + "</p>",
    ]
    for scope in metrics["scopes"]:
        sid = scope["scope_id"]
        own = [e for e in metrics["case_examples"] if e["scope_id"] == sid]
        counts = [
            r
            for r in metrics["condition_counts"]
            if r["scope_id"] == sid and r["condition"] == "all"
        ]
        type_label = (
            "한 계열 탐색"
            if scope["bank_scope"] == "family_exploratory_candidate"
            else "여러 계열 후보"
        )
        parts.append(f"<section><h2>{html.escape(scope['primary_type'])} · {type_label}</h2>")
        parts.append(
            f"<p>27B · 55층 · 추론 OFF · 강도 {scope['alpha']}<br>"
            f"입력 {scope['unique_inputs']}개 · 의미 계열 {scope['semantic_lineage_count']}개 · "
            f"조건 {scope['available_condition_slots']}/{scope['planned_condition_slots']}개 회수 "
            f"(사용 불가 {scope['unavailable_condition_slots']}개)</p>"
        )
        parts.append(
            "<p class='note'>입력 수와 조건 수는 다름. "
            "같은 문항의 기준·특징·무작위 방향 비교를 새 문항으로 세지 않음.</p>"
        )
        for e in [e for e in own if e["arm"] == "baseline" and e["condition"] == "trap"]:
            parts.append(
                "<div class='question'><strong>실제 함정 문항</strong><br>"
                + html.escape(e["prompt"])
                + f"<p>정답 <strong>{html.escape(e['correct_answer'])}</strong> · "
                f"실제 기준 답 <strong>{html.escape(e['before_answer'])}</strong> "
                f"({LABELS[e['before_label']]}) · "
                f"사전 지정 오답 {html.escape(e['designated_foil'])}</p></div>"
            )
        parts.append(
            "<table><thead><tr><th>조건</th><th>정답 / 전체 입력</th>"
            "<th>그 외 오답 교정</th><th>정답 손상</th><th>사용 불가</th></tr></thead><tbody>"
        )
        for r in counts:
            aliases = r["requested_width_aliases"]
            name = (
                "기준"
                if r["arm"] == "baseline"
                else "동일 상태 확인"
                if r["arm"] == "identity"
                else r["arm"]
            )
            if len(aliases) > 1:
                name += " (K8·K24 동일 묶음)"
            parts.append(
                f"<tr><td>{html.escape(name)}</td><td>{r['correct']}/{r['planned_inputs']}</td>"
                f"<td>{r['OTHER_to_correct']}</td><td>{r['correct_to_noncorrect']}</td><td>{r['unavailable_inputs']}</td></tr>"
            )
        parts.append(
            "</tbody></table><h3>문항별 실제 답</h3><table><thead><tr><th>입력</th>"
            "<th>정답</th><th>기준</th><th>K8</th><th>K24</th>"
            "<th>무작위 방향 3개</th></tr></thead><tbody>"
        )
        case_ids = list(dict.fromkeys(e["case_id"] for e in own))
        for cid in case_ids:
            rows = {e["arm"]: e for e in own if e["case_id"] == cid}
            b = rows["baseline"]

            def cell(arm):
                e = rows.get(arm)
                if (
                    e is None
                    and arm == "K8"
                    and 8 in rows.get("K24", {}).get("requested_width_aliases", [])
                ):
                    return "K24와 동일 묶음"
                if e is None or not e["available"]:
                    return "사용 불가"
                suffix = " (변화 없음)" if e["zero_edit"] is True and arm.startswith("K") else ""
                return html.escape(e["after_answer"]) + suffix + " · " + LABELS[e["after_label"]]

            parts.append(
                f"<tr><td>{html.escape(b['condition_korean'])}</td><td>{html.escape(b['correct_answer'])}</td>"
                f"<td>{cell('baseline')}</td><td>{cell('K8')}</td><td>{cell('K24')}</td>"
                f"<td>{' / '.join(cell('RD_' + str(s)) for s in science.SEEDS)}</td></tr>"
            )
        parts.append(
            "</tbody></table><p class='note'>물리 상태 "
            + str(scope["unique_recipient_physical_states"])
            + "개로 중복 제거. 무작위 방향은 동일 입력의 비교 조건이며 독립 재현 횟수가 아님. "
            "같은 물리 변화인 조건 목록은 physical_equivalence.csv 참고.</p></section>"
        )
    parts.append("<h2>실행 현황</h2><table><tr><th>실험</th><th>상태</th><th>결과 포함</th></tr>")
    for e in metrics["execution_status"]:
        parts.append(
            "<tr><td><code>"
            + html.escape(e["job_id"])
            + "</code></td><td>"
            + html.escape(e["status"])
            + "</td><td>"
            + ("FULL 감사 통과" if e["included_in_results"] else "미포함")
            + "</td></tr>"
        )
    parts.append("</table></html>")
    return "\n".join(parts)


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(buffer, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            # JSON-quoted strings keep raw model text exact and inert in spreadsheet apps.
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                    if isinstance(v, (str, list, dict))
                    else v
                    for k, v in row.items()
                }
            )
    return buffer.getvalue().encode("utf-8-sig")


def export(metrics, output=OUT, *, root=ROOT):
    """Explicit dedicated local output only. Nothing is written before a verified run exists."""
    if not metrics["scopes"]:
        return {"written": False, "reason": "waiting_verified_FULL_type_bank_results"}
    root = Path(root).resolve()
    target = Path(output)
    target = (target if target.is_absolute() else root / target).resolve()
    if not target.is_relative_to(root / OUT):
        raise ValueError("Dedicated_type_bank_presentation_output_required")
    manifest_path = target / "export_manifest.json"
    if (
        target.exists()
        and any(target.iterdir())
        and (not manifest_path.is_file() or load(manifest_path).get("exporter") != EXPORTER)
    ):
        raise ValueError("Unrelated_existing_output_directory_must_be_preserved")
    target.mkdir(parents=True, exist_ok=True)
    payload = {**metrics, "as_of_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat()}
    files = {"metrics.json": encoded(payload), "report.html": html_report(payload).encode("utf8")}
    for filename, key in (
        ("condition_counts.csv", "condition_counts"),
        ("case_examples.csv", "case_examples"),
        ("physical_equivalence.csv", "physical_equivalence"),
        ("execution_status.csv", "execution_status"),
    ):
        files[filename] = csv_bytes(payload[key])
    manifest = {
        "exporter": EXPORTER,
        "as_of_kst": payload["as_of_kst"],
        "verified_run_count": payload["verified_run_count"],
        "files": {
            name: {"size_bytes": len(raw), "sha256": digest(raw)} for name, raw in files.items()
        },
        "source_evidence": [e for s in payload["scopes"] for e in s["source_evidence"]],
        "queue_writes": 0,
        "model_generation_calls": 0,
        "SAE_encoding_calls": 0,
    }
    files["export_manifest.json"] = encoded(manifest)  # Publication commit written last.
    for name, raw in files.items():
        descriptor, temporary = tempfile.mkstemp(prefix=".type_bank_", dir=target)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target / name)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return {
        "written": True,
        "output_directory": target.relative_to(root).as_posix(),
        "verified_runs": payload["verified_run_count"],
        "files": list(files),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / protocol.AUDIT_QUEUE)
    parser.add_argument(
        "--state",
        type=Path,
        default=ROOT / "results/analysis/targeted_validation_20261007/state.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / OUT)
    parser.add_argument(
        "--write", action="store_true", help="Explicit local presentation exports only"
    )
    args = parser.parse_args()
    items, execution = collect(load(args.queue), load(args.state))
    metrics = assemble(items, execution)
    result = export(metrics, args.output) if args.write else {"written": False}
    print(
        json.dumps(
            {
                **result,
                "verified_runs": len(items),
                "execution_status": execution,
                "scope_count": len(metrics["scopes"]),
                "queue_writes": 0,
                "model_generation_calls": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

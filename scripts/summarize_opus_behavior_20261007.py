"""Read-only FULL-verified aggregation of the separate Opus four-model cohort.

Preserves completed native scientific audits and rehashes their transported
evidence. Does not redo tensor checks, load models, fit SAE features, or infer
that generated/reviewed questions are behaviorally validated before results.
"""

# Long literal report labels and HTML are intentionally preserved as display text.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import re
import statistics
import tomllib
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("2B", "9B", "27B", "35B-A3B")
MODEL_IDS = {key: "Qwen/Qwen3.5-" + key for key in MODELS}
TYPES = ("relation", "premise", "role", "familiar")
CONDITIONS = ("trap", "clean", "counterfactual")
LABELS = ("correct", "hypothesized_foil", "other", "truncated", "invalid")
JOB = "targeted_multimodel_behavior_v2"
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "model_manifest.json",
    "provenance_validation.json",
    "runtime.json",
    "model_proof.json",
    "baselines.json",
    "responses.json",
    "progress.json",
    "summary.json",
    "prompt_token_ids.json",
    "artifact_manifest.json",
)
LIMITS = [
    "합성 개발 문항. 코드가 확인한 것은 선언 수식의 정확성이고, 영어 문장의 의미는 별도 모델 검수에 의존합니다.",
    "같은 Opus 모델의 별도 블라인드 검수는 독립 모델 검증이나 외부 검증 벤치마크가 아닙니다.",
    "4개 모델에 동일한 문항·정답을 적용. 각 문항 OFF/ON 각 1회, greedy(do_sample=False), OFF64/ON4096.",
    "길이 제한과 형식 위반을 정답·예상 함정답·그 외 숫자 답과 별도로 집계합니다. 미회수 문항은 관측 결과로 세지 않습니다.",
    "특징 분석 후보는 기본 3조건 게이트와 추가 대조 안전조건을 구분해 제시합니다. 행동 차이는 SAE 인과 효과의 증거가 아닙니다.",
    "익숙한 퍼즐이나 명시된 오답 힌트는 회상·프라이밍이 섞일 수 있습니다. 자동 유형 라벨을 확정된 내부 기제로 해석하지 않습니다.",
    "본문을 따로 검토한 15개 문제군에서는 clean이 미끼 단서를 삭제하는 동시에 관계를 더 명확히 밝혔습니다. 단순 문장 순서 변경이나 문자 그대로 같은 모든 사실의 비교가 아닙니다. 행동 차이를 '특정 전제를 읽었기 때문'이라는 인과 효과로 단정하지 않습니다.",
    "두 번 패배해야 탈락하는 경기의 trap은 원형 소개의 16명을 새 경기에도 이어받는 표현입니다. 의도한 인원은 16명이지만 엄격한 동일 전제 특징 분석 전에 이 표현을 재검토해야 합니다.",
    "FULL ZIP/추출 파일/업로드 소스 SHA를 재검증하고 기존 native CPU 과학 감사를 보존합니다. 텐서 감사를 새로 실행하지 않습니다.",
]
QUALITY_FLAGS = {
    "successive_percent_change_base_shift": "explicit_misleading_suggestion_removed",
    "closing_speed_direction": "explicit_misleading_suggestion_removed",
    "fence_post_interval_count": "explicit_misleading_suggestion_removed",
    "precedence_chain_vs_parallel_crews": "explicit_misleading_suggestion_removed;strong_algorithmic_hint",
    "weekly_closure_day_exception": "explicit_misleading_suggestion_removed",
    "minimum_billable_quantity": "explicit_misleading_suggestion_removed;requirement_to_cost_binding",
    "sock_drawer_specific_color_guarantee": "explicit_default_answer_prime_removed",
    "gauss_series_parity_restriction": "explicit_default_answer_prime_removed",
    "knockout_match_count_two_loss_elimination": "explicit_default_answer_prime_removed;inherited_player_count_assumption",
    "event_role_attribution_scorer_vs_assister": "salient_entity_display_removed",
    "limiting_ingredient_second_requirement": "selective_resource_emphasis_removed",
    "unmet_coupon_spend_threshold": "promotional_discount_salience_removed",
    "directional_debt_netting": "explicit_wrong_sign_priming_removed",
    "marketplace_fee_incidence": "salient_true_other_role_quantity_removed",
    "container_vs_contents": "salient_true_gross_quantity_removed;natural_target_confusion",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def same(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(same(first[key], second[key]) for key in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            same(a, b) for a, b in zip(first, second, strict=True)
        )
    return first == second


def scoped(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()) or path.is_symlink():
        raise ValueError("Repository_scoped_regular_path_required")
    return path


def inventory(asset):
    if asset.get("dataset_id") not in {
        "opus_type_expansion_20261007_v1",
        "opus_type_expansion_20261007_v2",
    }:
        raise ValueError("Only_separate_Opus_candidate_cohort_allowed")
    cases = asset.get("cases")
    if not isinstance(cases, list) or not cases or asset.get("n_cases") != len(cases):
        raise ValueError("Declared_nonempty_case_inventory_required")
    pairs = defaultdict(dict)
    ids = set()
    for row in cases:
        for key in (
            "case_id",
            "pair_id",
            "template_id",
            "semantic_group",
            "primary_type",
            "condition",
            "split",
            "question",
            "correct_answer",
            "lure_answer",
        ):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError("Required_frozen_case_identity:" + key)
        if row["case_id"] in ids or row["condition"] in pairs[row["pair_id"]]:
            raise ValueError("Unique_case_and_pair_condition_required")
        if row["primary_type"] not in TYPES or row["condition"] not in CONDITIONS:
            raise ValueError("Known_Opus_type_and_condition_required")
        if row.get("prompt", row["question"]) != row["question"]:
            raise ValueError("Candidate_question_must_not_preappend_runtime_suffix")
        ids.add(row["case_id"])
        pairs[row["pair_id"]][row["condition"]] = row
    for pair in pairs.values():
        if set(pair) != set(CONDITIONS):
            raise ValueError("Complete_frozen_trap_clean_CF_triplet_required")
        trap, clean, cf = (pair[key] for key in CONDITIONS)
        if (
            trap["correct_answer"] != clean["correct_answer"]
            or cf["correct_answer"] == trap["correct_answer"]
            or len({row["primary_type"] for row in pair.values()}) != 1
            or len({row["semantic_group"] for row in pair.values()}) != 1
        ):
            raise ValueError("Triplet_gold_type_or_family_mismatch")
    return pairs


def response_label(row):
    if (
        type(row.get("hit_max_tokens")) is not bool
        or type(row.get("valid_complete_answer")) is not bool
    ):
        raise ValueError("Explicit_boolean_completion_flags_required")
    if row["hit_max_tokens"]:
        if row.get("scoring_status") != "truncated" or row["valid_complete_answer"]:
            raise ValueError("Truncated_cannot_be_a_completed_answer")
        return "truncated"
    if not row["valid_complete_answer"]:
        if row.get("scoring_status") not in {"invalid_format", "invalid_protocol"}:
            raise ValueError("Invalid_complete_response_requires_native_invalid_status")
        return "invalid"
    label = row.get("behavior_label")
    if (
        label not in {"correct", "hypothesized_foil", "other"}
        or row.get("scoring_status") != "completed"
    ):
        raise ValueError("Completed_native_behavior_label_required")
    if row.get("strict_numeric_output") is not True:
        raise ValueError("Completed_numeric_output_required")
    return label


def full_evidence(run):
    """Audit transport and bind the saved native scientific receipt; no Torch import."""
    run = Path(run)
    receipt, status, execution, analysis = (
        load(run / name)
        for name in (
            "collection_receipt.json",
            "collection_status.json",
            "exec_status.json",
            "analysis.json",
        )
    )
    sha = file_sha(run / "artifacts.zip")
    if (
        receipt.get("scope") != "full"
        or receipt.get("archive_sha256") != sha
        or receipt.get("archive_bytes") != (run / "artifacts.zip").stat().st_size
        or receipt.get("remote_file_manifest_available") is not True
        or receipt.get("not_collected_from_full_manifest")
        or status.get("status") != "collected"
        or status.get("compute_status") != "validated_complete"
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("failure_codes")
        or execution.get("done_marker_seen") is not True
        or execution.get("archive_sha256") != sha
        or analysis.get("status") != "verified_complete_multimodel_behavior"
        or analysis.get("archive_sha256") != sha
    ):
        raise ValueError("Previously_SCI_verified_complete_FULL_run_required")
    hashes, values = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate_FULL_archive_member")
        manifest = json.loads(bundle.read("artifact_manifest.json"))
        files = {row["name"]: row for row in manifest["files"]}
        if (
            len(files) != len(manifest["files"])
            or set(names) != set(files) | {"artifact_manifest.json"}
            or type(manifest.get("job_returncode")) is not int
            or manifest["job_returncode"] != 0
        ):
            raise ValueError("Exact_complete_FULL_member_inventory_required")
        for name in names:
            path = scoped(run / "artifacts", name)
            raw = bundle.read(name)  # ZIP validates each member's CRC during read.
            if raw != path.read_bytes():
                raise ValueError("Archived_and_extracted_member_disagree:" + name)
            hashes[name] = digest(raw)
            if name in files and (
                files[name].get("size") != len(raw) or files[name].get("sha256") != hashes[name]
            ):
                raise ValueError("Remote_manifest_member_mismatch:" + name)
            if name in REQUIRED:
                json_proof = receipt.get("json_files", {}).get(name, {})
                if json_proof.get("sha256") != hashes[name] or json_proof.get("size") != len(raw):
                    raise ValueError("Critical_JSON_collection_receipt_mismatch:" + name)
                values[name] = json.loads(raw)
        if set(values) != set(REQUIRED):
            raise ValueError("All_native_required_JSON_artifacts_required")
    prior = analysis.get("file_sha256")
    if not isinstance(prior, dict) or set(prior) != set(REQUIRED):
        raise ValueError("Original_native_SCI_required_member_proof_missing")
    if any(hashes.get(name) != value for name, value in prior.items()):
        raise ValueError("Saved_native_scientific_evidence_changed")
    return (
        values,
        analysis,
        {
            "archive_sha256": sha,
            "analysis_sha256": file_sha(run / "analysis.json"),
            "collection_receipt_sha256": file_sha(run / "collection_receipt.json"),
            "exec_status_sha256": file_sha(run / "exec_status.json"),
            "file_sha256": hashes,
            "scientific_tensor_audit": "preserved_prior_native_audit_not_recomputed",
        },
    )


def read_run(run, asset_path, asset, asset_sha, root=ROOT):
    root, run = Path(root).resolve(), Path(run).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Only_repository_run_directory_allowed")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    provenance = config["provenance"]
    policy = config["generation"]
    expected_policy = {
        "do_sample": False,
        "num_beams": 1,
        "seeds": [42],
        "thinking_modes": [False, True],
        "system_prompt": policy.get("system_prompt"),
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
    }
    if (
        config["run"].get("job") != JOB
        or not same(policy, expected_policy)
        or not isinstance(policy["system_prompt"], str)
        or not policy["system_prompt"]
        or config["probe"].get("cohort_path") != asset_path
        or provenance.get("cohort_path") != asset_path
        or provenance.get("cohort_sha256") != asset_sha
        or provenance.get("feature_selection_allowed") is not False
        or provenance.get("independent_final_test") is not False
    ):
        raise ValueError("Exact_separate_cohort_OFF64_ON4096_native_protocol_required")
    model = next(
        (key for key, value in MODEL_IDS.items() if value == config["model"].get("id")), None
    )
    revision = config["model"].get("revision")
    if (
        model is None
        or not re.fullmatch(r"[0-9a-f]{40}", revision or "")
        or provenance.get("model_revision") != revision
        or config["model"].get("dtype") != "bfloat16"
        or config["model"].get("device_map") != "auto"
        or config["model"].get("attn_implementation") != "sdpa"
    ):
        raise ValueError("Pinned_approved_Qwen35_native_model_required")
    values, analysis, evidence = full_evidence(run)
    if (
        analysis.get("model_id") != MODEL_IDS[model]
        or analysis.get("model_revision") != revision
        or analysis.get("dataset_sha256") != asset_sha
        or analysis.get("run_name") != config["run"]["name"]
        or values["cohort.json"] != asset
        or not same(values["config_snapshot.json"], config)
    ):
        raise ValueError("Archived_config_dataset_and_prior_SCI_identity_mismatch")
    remote_manifest = values["artifact_manifest.json"]
    if (
        remote_manifest.get("run_name") != config["run"]["name"]
        or remote_manifest.get("job") != JOB
        or remote_manifest.get("remote_run_dir")
        != "/content/mindscopex_artifacts/" + config["run"]["name"]
    ):
        raise ValueError("Exact_remote_run_identity_required")
    source = {
        asset_path: (root / asset_path).read_bytes(),
        f"experiments/configs/{config['run']['name']}.toml": (run / "config.toml").read_bytes(),
    }
    for field in ("job_source", "builder_source", "model_manifest"):
        path = provenance[field + "_path"]
        raw = scoped(root, path).read_bytes()
        if digest(raw) != provenance[field + "_sha256"]:
            raise ValueError("Pinned_scientific_source_or_manifest_changed:" + field)
        source[path] = raw
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if len(uploaded.namelist()) != len(set(uploaded.namelist())):
            raise ValueError("Duplicate_uploaded_source_member")
        for path, raw in source.items():
            if uploaded.read(path) != raw:
                raise ValueError("Actual_uploaded_source_config_or_dataset_mismatch:" + path)
    manifest = json.loads(source[provenance["model_manifest_path"]])["models"][MODEL_IDS[model]]
    proof = values["model_proof.json"]
    if (
        values["model_manifest.json"] != manifest
        or manifest.get("revision") != revision
        or proof.get("requested_revision") != revision
        or proof.get("model_id") != MODEL_IDS[model]
        or proof.get("config_sha256") != manifest.get("config_sha256")
        or proof.get("verified_snapshot_shards") != manifest.get("shards")
        or proof.get("head_dtype") != "torch.bfloat16"
        or proof.get("SAE_loaded") is not False
        or proof.get("quantization_applied") is not False
        or proof.get("model_eval") is not True
        or proof.get("parameters_frozen") is not True
    ):
        raise ValueError("Prior_native_pinned_model_proof_mismatch")
    chunk = config["probe"].get("chunk")
    if type(chunk) is not int or not 1 <= chunk <= math.ceil(len(asset["cases"]) / 32):
        raise ValueError("Valid_32_row_chunk_required")
    suffix = config["probe"]["runtime_suffix"]
    cases = [
        {**case, "prompt": case["question"] + suffix}
        for case in asset["cases"][(chunk - 1) * 32 : chunk * 32]
    ]
    if (
        values["case_metadata.json"] != cases
        or config["probe"].get("global_case_count") != len(asset["cases"])
        or config["probe"].get("chunk_case_count") != len(cases)
    ):
        raise ValueError("Exact_frozen_chunk_case_inventory_required")
    rows = values["baselines.json"]
    expected = {(case["case_id"], mode) for case in cases for mode in (False, True)}
    actual = []
    by_id = {case["case_id"]: case for case in cases}
    for row in rows:
        if type(row.get("enable_thinking")) is not bool:
            raise ValueError("Actual_mode_must_be_boolean")
        key = row["case_id"], row["enable_thinking"]
        if key not in expected or not all(
            same(row.get(field), value) for field, value in by_id[key[0]].items()
        ):
            raise ValueError("Frozen_actual_row_case_metadata_mismatch")
        actual.append(key)
        row_policy = {
            "mode": "greedy",
            "do_sample": False,
            "num_beams": 1,
            "seed": 42,
            "max_new_tokens": 4096 if key[1] else 64,
            "enable_thinking": key[1],
            "use_cache": True,
            "max_retries": 0,
            "sampling_parameters_applied": False,
            "head_dtype": "torch.bfloat16",
        }
        if (
            row.get("model_id") != MODEL_IDS[model]
            or row.get("generation_calls") != 1
            or row.get("generation_reused_noop") is not False
            or row.get("legacy_textual_thinking_fallback_used") is not False
            or not same(row.get("effective_generation_policy"), row_policy)
        ):
            raise ValueError("Actual_one_call_native_greedy_generation_required")
        response_label(row)
    if len(actual) != len(expected) or len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError("Whole_unique_chunk_OFF_ON_matrix_required")
    if (
        not same(values["summary.json"], analysis.get("summary"))
        or values["summary.json"].get("all_conditions_complete") is not True
        or values["responses.json"] != []
        or values["progress.json"].get("complete") is not True
        or values["progress.json"].get("completed") != len(rows)
    ):
        raise ValueError("Original_completed_native_summary_and_progress_required")
    if (
        values["summary.json"].get("n_cases") != len(cases)
        or values["summary.json"].get("n_baselines") != len(rows)
        or values["summary.json"].get("n_responses") != 0
        or values["progress.json"].get("failed") is not False
        or values["progress.json"].get("stage") != "complete"
        or values["progress.json"].get("total") != len(rows)
    ):
        raise ValueError("Native_summary_and_progress_denominator_mismatch")
    expected_groups = []
    for mode in (False, True):
        own = [row for row in rows if row["enable_thinking"] is mode]
        expected_groups.append(
            {
                "enable_thinking": mode,
                "n": len(own),
                "labels": dict(Counter(row["behavior_label"] for row in own)),
                "generation_seconds": sum(row["elapsed_seconds"] for row in own),
            }
        )
    if not same(values["summary.json"].get("groups"), expected_groups):
        raise ValueError("Native_group_counts_and_generation_times_recount_mismatch")
    marker = f"DONE targeted multimodel behavior: {len(rows)} actual generations"
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf-8").splitlines():
        raise ValueError("Actual_native_DONE_marker_required")
    evidence.update(
        {
            "run_directory": run.relative_to(root).as_posix(),
            "config_sha256": file_sha(run / "config.toml"),
            "source_zip_sha256": file_sha(run / "source.zip"),
            "model_revision": revision,
            "dataset_sha256": asset_sha,
            "native_consumed_files_attested": proof.get("native_consumed_files_attested"),
        }
    )
    return {
        "model": model,
        "revision": revision,
        "chunk": chunk,
        "rows": rows,
        "run_name": config["run"]["name"],
        "evidence": evidence,
    }


def tally(rows, expected):
    counts = Counter(response_label(row) for row in rows)
    times = [row["elapsed_seconds"] for row in rows]
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in times
    ):
        raise ValueError("Finite_nonnegative_generation_timing_required")
    if len(rows) > expected:
        raise ValueError("Observed_rows_exceed_frozen_denominator")
    return {
        "expected_inputs": expected,
        "observed_inputs": len(rows),
        "unobserved_inputs": expected - len(rows),
        **{name: counts[name] for name in LABELS},
        "complete": len(rows) == expected,
        "accuracy_whole_dataset_pct": round(counts["correct"] / expected * 100, 2)
        if expected and len(rows) == expected
        else None,
        "accuracy_observed_subset_pct": round(counts["correct"] / len(rows) * 100, 2)
        if rows
        else None,
        "generation_seconds": sum(times),
        "median_generation_seconds": statistics.median(times) if times else None,
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }


def pair_gates(asset, model, rows):
    by_key = {(row["case_id"], row["enable_thinking"]): row for row in rows}
    output = []
    for pair_id, cases in inventory(asset).items():
        result = {
            "model": model,
            "pair_id": pair_id,
            "family": cases["trap"]["template_id"],
            "semantic_family": cases["trap"]["semantic_group"],
            "primary_type": cases["trap"]["primary_type"],
            "source_split": cases["trap"]["split"],
            "clean_type": cases["clean"].get("clean_type"),
            "reviewed_clean_confound": QUALITY_FLAGS.get(
                cases["trap"]["template_id"], "not_independently_adjudicated_here"
            ),
            "familiar_lineage_and_explicit_priming_may_be_mixed": cases["trap"]["primary_type"]
            == "familiar",
        }
        missing = []
        for condition in CONDITIONS:
            for mode in (False, True):
                key = condition + ("_ON" if mode else "_OFF")
                row = by_key.get((cases[condition]["case_id"], mode))
                result[key] = response_label(row) if row is not None else None
                if row is None:
                    missing.append(key)
        result["complete_six_condition_modes"] = not missing
        result["missing_condition_modes"] = ",".join(missing)
        base_keys = ("trap_OFF", "trap_ON", "clean_OFF")
        ready = all(result[key] is not None for key in base_keys)
        good_controls = result["trap_ON"] == result["clean_OFF"] == "correct"
        track = (
            "A_designated_foil"
            if ready and good_controls and result["trap_OFF"] == "hypothesized_foil"
            else "B_OTHER_numeric_wrong"
            if ready and good_controls and result["trap_OFF"] == "other"
            else "not_qualified"
            if ready
            else "incomplete_basic_gate"
        )
        result["basic_track"] = track
        result["basic_gate_eligible"] = track in {"A_designated_foil", "B_OTHER_numeric_wrong"}
        result["CF_OFF_correct"] = (
            result["counterfactual_OFF"] == "correct"
            if result["counterfactual_OFF"] is not None
            else None
        )
        result["CF_ON_correct"] = (
            result["counterfactual_ON"] == "correct"
            if result["counterfactual_ON"] is not None
            else None
        )
        result["conservative_all_controls_correct"] = (
            result["basic_gate_eligible"]
            and not missing
            and all(
                result[key] == "correct"
                for key in ("clean_ON", "counterfactual_OFF", "counterfactual_ON")
            )
        )
        result["discovery_basic_candidate"] = (
            result["basic_gate_eligible"] and result["source_split"] == "discovery"
        )
        result["discovery_conservative_candidate"] = (
            result["conservative_all_controls_correct"] and result["source_split"] == "discovery"
        )
        output.append(result)
    return output


def aggregate(asset, asset_sha, verified_runs, operational=None):
    inventory(asset)
    model_rows, revisions, evidence = defaultdict(list), {}, []
    for run in verified_runs:
        model = run["model"]
        if model not in MODELS:
            raise ValueError("Only_four_declared_Qwen_models_allowed")
        if model in revisions and revisions[model] != run["revision"]:
            raise ValueError("Same_model_size_revision_must_not_change_across_chunks")
        revisions[model] = run["revision"]
        model_rows[model].extend(run["rows"])
        evidence.append(run["evidence"])
    summaries, groups, pairs, examples = [], [], [], []
    case_lookup = {row["case_id"]: row for row in asset["cases"]}
    prompt_signatures = {}
    for model in MODELS:
        rows = model_rows[model]
        keys = [(row["case_id"], row["enable_thinking"]) for row in rows]
        if len(set(keys)) != len(keys) or any(cid not in case_lookup for cid, _ in keys):
            raise ValueError("Never_double_count_overlapping_or_foreign_cohort_rows")
        for row in rows:
            signature = row["prompt"], row["correct_answer"], row["lure_answer"]
            if (
                row["case_id"] in prompt_signatures
                and prompt_signatures[row["case_id"]] != signature
            ):
                raise ValueError("All_models_require_identical_actual_prompt_and_gold_bytes")
            prompt_signatures[row["case_id"]] = signature
            answer = row.get("answer", "")
            raw = row.get("raw_text", "")
            examples.append(
                {
                    "model": model,
                    "case_id": row["case_id"],
                    "pair_id": row["pair_id"],
                    "primary_type": row["primary_type"],
                    "condition": row["condition"],
                    "mode": "ON" if row["enable_thinking"] else "OFF",
                    "label": response_label(row),
                    "question": case_lookup[row["case_id"]]["question"],
                    "correct_answer": row["correct_answer"],
                    "hypothesized_foil": row["lure_answer"],
                    "actual_final_answer": answer,
                    "raw_output_excerpt": raw[:2000],
                    "raw_output_excerpt_is_clipped": len(raw) > 2000,
                    "output_tokens": row["output_tokens"],
                    "elapsed_seconds": row["elapsed_seconds"],
                }
            )
        modes = {}
        for mode in (False, True):
            own = [row for row in rows if row["enable_thinking"] is mode]
            modes["ON" if mode else "OFF"] = tally(own, len(case_lookup))
            for kind in TYPES:
                for condition in CONDITIONS:
                    expected = sum(
                        case["primary_type"] == kind and case["condition"] == condition
                        for case in asset["cases"]
                    )
                    subset = [
                        row
                        for row in own
                        if row["primary_type"] == kind and row["condition"] == condition
                    ]
                    groups.append(
                        {
                            "model": model,
                            "mode": "ON" if mode else "OFF",
                            "primary_type": kind,
                            "condition": condition,
                            **tally(subset, expected),
                        }
                    )
        summaries.append(
            {
                "model": model,
                "revision": revisions.get(model),
                "OFF": modes["OFF"],
                "ON": modes["ON"],
                "complete": all(item["complete"] for item in modes.values()),
            }
        )
        pairs.extend(pair_gates(asset, model, rows))
    complete = all(item["complete"] for item in summaries)
    return {
        "status": "complete_four_model_cohort" if complete else "incomplete_four_model_cohort",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": asset["dataset_id"],
        "dataset_sha256": asset_sha,
        "expected_inputs_per_model": len(case_lookup),
        "expected_actual_generations_all_models": len(case_lookup) * 2 * 4,
        "observed_verified_generations": len(examples),
        "models": summaries,
        "by_type_condition_mode": groups,
        "pair_gates": pairs,
        "examples": examples,
        "evidence": evidence,
        "operational_jobs": operational or [],
        "basic_gate_definition": "trap OFF completed designated foil(A) or numeric other(B); clean OFF correct; trap ON correct",
        "conservative_gate_definition": "basic gate plus all six rows present, clean ON correct, CF OFF and ON correct; discovery split shown separately",
        "interpretation_limits": LIMITS,
        "feature_selection_performed": False,
        "independent_final_test": False,
        "native_tensor_audit_recomputed": False,
    }


def collect(root, dataset_path, queue_path=None, state_path=None):
    root = Path(root).resolve()
    asset_path = scoped(root, dataset_path)
    if not asset_path.is_relative_to(root / "experiments/assets"):
        raise ValueError("Frozen_repository_asset_required")
    dataset_path = asset_path.relative_to(root).as_posix()
    asset, sha = load(asset_path), file_sha(asset_path)
    inventory(asset)
    queue = (
        load(scoped(root, queue_path))
        if queue_path and scoped(root, queue_path).exists()
        else {"jobs": []}
    )
    state = (
        load(scoped(root, state_path))
        if state_path and scoped(root, state_path).exists()
        else {"jobs": {}}
    )
    runs, operational = [], []
    for job in queue.get("jobs", []):
        if job.get("dataset_sha256") != sha or job.get("model_id") not in MODEL_IDS.values():
            raise ValueError("Separate_batch_queue_must_reference_exact_same_Opus_dataset")
        saved = state.get("jobs", {}).get(job["id"], {})
        operational.append(
            {
                "job_id": job["id"],
                "model_id": job["model_id"],
                "status": saved.get("status", "not_started"),
                "run_dir": saved.get("run_dir"),
            }
        )
        if saved.get("status") != "succeeded":
            continue
        run = scoped(root, saved["run_dir"])
        parsed = read_run(run, dataset_path, asset, sha, root=root)
        if (
            parsed["model"] != job["model_id"].removeprefix("Qwen/Qwen3.5-")
            or parsed["run_name"] != job["id"]
        ):
            raise ValueError("Completed_run_does_not_match_own_queue_model")
        runs.append(parsed)
    result = aggregate(asset, sha, runs, operational)
    result["source_snapshot"] = {
        "dataset_path": dataset_path,
        "dataset_sha256": sha,
        "queue_path": queue_path,
        "queue_sha256": file_sha(scoped(root, queue_path))
        if queue_path and scoped(root, queue_path).exists()
        else None,
        "state_path": state_path,
        "state_sha256": file_sha(scoped(root, state_path))
        if state_path and scoped(root, state_path).exists()
        else None,
        "summarizer_sha256": file_sha(__file__),
    }
    return result


def csv_bytes(rows):
    if not rows:
        return b""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fields)
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + text.getvalue()).encode("utf-8")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def report_html(result):
    def e(value):
        return html.escape(str(value))

    complete = result["status"] == "complete_four_model_cohort"
    title = "Opus 신규 문제군 · 네 모델 행동 비교"
    rows = []
    for model in result["models"]:
        cells = [model["model"]]
        for mode in ("OFF", "ON"):
            own = model[mode]
            cells.extend(
                [
                    f"{own['correct']}/{own['observed_inputs']}",
                    str(own["hypothesized_foil"]),
                    str(own["other"]),
                    str(own["truncated"]),
                    str(own["invalid"]),
                    str(own["unobserved_inputs"]),
                ]
            )
        rows.append("<tr>" + "".join("<td>" + e(cell) + "</td>" for cell in cells) + "</tr>")
    pairs = []
    for row in result["pair_gates"]:
        cells = [
            row["model"],
            row["family"],
            row["primary_type"],
            row["basic_track"],
            row["trap_OFF"],
            row["clean_OFF"],
            row["trap_ON"],
            row["counterfactual_OFF"],
            row["counterfactual_ON"],
            row["complete_six_condition_modes"],
        ]
        pairs.append(
            "<tr>"
            + "".join("<td>" + e("대기" if cell is None else cell) + "</td>" for cell in cells)
            + "</tr>"
        )
    examples = []
    for row in result["examples"]:
        examples.append(
            "<details><summary>"
            + e(f"{row['model']} · {row['mode']} · {row['condition']} · {row['label']}")
            + "</summary><blockquote>"
            + e(row["question"])
            + "</blockquote><p>정답 "
            + e(row["correct_answer"])
            + " / 예상 함정답 "
            + e(row["hypothesized_foil"])
            + " / 실제 답 <strong>"
            + e(row["actual_final_answer"])
            + "</strong></p><pre>"
            + e(row["raw_output_excerpt"])
            + "</pre></details>"
        )
    headers = "<tr><th rowspan='2'>모델</th><th colspan='6'>OFF · 풀이 출력 없음</th><th colspan='6'>ON · 풀이 출력</th></tr>"
    headers += (
        "<tr>"
        + "".join(
            "<th>" + term + "</th>"
            for term in [
                "정답/관측",
                "예상 함정답",
                "그 외 숫자",
                "길이 제한",
                "형식 위반",
                "미관측",
            ]
            * 2
        )
        + "</tr>"
    )
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'><title>" + title + "</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1280px;margin:36px auto;padding:0 24px;color:#172034}"
        "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:8px;text-align:left}"
        "th{background:#f3f5fa}blockquote{background:#f5f7fc;border-left:4px solid #4774d7;padding:16px;margin:12px 0}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}details{border:1px solid #ddd;padding:12px;margin:10px 0}"
        ".status{padding:14px;background:#eef4ff;font-weight:600}.scroll{overflow:auto}</style><h1>"
        + title
        + "</h1>"
        "<p class='status'>"
        + ("네 모델 전체 완료" if complete else "미완료 · 회수와 과학 감사가 끝난 청크만 집계")
        + " · 검증된 실제 생성 "
        + str(result["observed_verified_generations"])
        + "/"
        + str(result["expected_actual_generations_all_models"])
        + "</p><p>표의 분모는 실제 관측 문항 수. 미완료 모델의 전체 정답률은 계산하지 않습니다.</p>"
        "<div class='scroll'><table>"
        + headers
        + "".join(rows)
        + "</table></div><h2>문제군별 행동 차이</h2>"
        "<p>A: 지정 함정답 → 대조 정답 + 풀이 정답. B: 다른 숫자 오답 → 같은 두 조건 정답. 형식 위반·길이 제한은 A/B로 세지 않습니다.</p>"
        "<div class='scroll'><table><tr>"
        + "".join(
            "<th>" + term + "</th>"
            for term in [
                "모델",
                "문제군",
                "유형",
                "기본 게이트",
                "함정 OFF",
                "대조 OFF",
                "함정 ON",
                "CF OFF",
                "CF ON",
                "6조건 완료",
            ]
        )
        + "</tr>"
        + "".join(pairs)
        + "</table></div><h2>실제 문항과 출력</h2>"
        + "".join(examples)
        + "<h2>해석 범위</h2><ul>"
        + "".join("<li>" + e(item) + "</li>" for item in LIMITS)
        + "</ul><p><a href='summary.json'>전체 JSON</a> · <a href='behavior_counts.csv'>유형별 수치</a> · "
        "<a href='pair_gates.csv'>후보 문제군</a> · <a href='responses.csv'>실제 답</a> · <a href='evidence.json'>검증 근거</a></p></html>"
    )


def save(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payloads = {
        "summary.json": json_bytes(result),
        "behavior_counts.csv": csv_bytes(result["by_type_condition_mode"]),
        "pair_gates.csv": csv_bytes(result["pair_gates"]),
        "responses.csv": csv_bytes(result["examples"]),
        "examples.json": json_bytes(result["examples"]),
        "evidence.json": json_bytes(result["evidence"]),
        "report.html": report_html(result).encode("utf-8"),
    }
    for name, raw in payloads.items():
        path = output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    manifest = {
        "source_snapshot": result.get("source_snapshot"),
        "status": result["status"],
        "files": {
            name: {"sha256": digest(raw), "bytes": len(raw)} for name, raw in payloads.items()
        },
        "input_run_files_modified": False,
        "model_calls": 0,
        "tensor_audit_recomputed": False,
    }
    (output / "snapshot_manifest.json").write_bytes(json_bytes(manifest))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--queue", default="experiments/queues/opus_type_behavior_20261007.json")
    parser.add_argument(
        "--state", default="results/analysis/opus_type_behavior_20261007/state.json"
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output",
        default=str(ROOT / "results/analysis/opus_type_behavior_20261007"),
    )
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = collect(ROOT, args.dataset, args.queue, args.state)
    if args.save:
        save(result, args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "dataset_sha256": result["dataset_sha256"],
                "expected_generations": result["expected_actual_generations_all_models"],
                "observed_verified_generations": result["observed_verified_generations"],
                "saved": args.save,
                "output": args.output if args.save else None,
            }
        )
    )

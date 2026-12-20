"""Read-only-by-default, fail-closed report for the J-Lens development pilot.

This checks the collected archive, not a scheduler's success flag.  It does not
claim a fresh tensor/gradient audit, and never reads an unsealed final-test file.
Only --save creates the JSON, CSV and HTML report.
"""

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
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/analysis/jlens_generalization_20261010"
PRESENTATION = ROOT / "results/analysis/presentation/2026-10-10"
MODELS = [
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.5-35B-A3B",
]
SHA = re.compile(r"[a-f0-9]{64}\Z")
DONE_OPTIONAL_OWN_RUNS = (
    {
        (f"research_20261010_jgen_v2_{size}", "jlens_generalization_v2_20261010")
        for size in ("2b", "9b", "27b", "35ba3b")
    }
    | {
        (f"research_20261010_jgen_final_{size}", "jlens_generalization_final_20261010")
        for size in ("2b", "9b", "27b", "35ba3b")
    }
    | {
        (f"research_20261010_jgen_bridge_final_{size}", "jlens_generalization_final_20261010")
        for size in ("2b", "9b", "27b", "35ba3b")
    }
)
REQUIRED = {
    "summary.json",
    "development.json",
    "candidates.json",
    "policy.json",
    "timings.json",
    "native_proof.json",
    "identity_checks.json",
    "job.log",
    "artifact_manifest.json",
}
FINAL_REQUIRED = {
    "summary.json",
    "final.json",
    "policy.json",
    "global_freeze_receipt.json",
    "timings.json",
    "native_proof.json",
    "identity_checks.json",
    "job.log",
    "artifact_manifest.json",
    "model_manifest.json",
    "case_metadata.json",
    "config_snapshot.json",
}
DEVELOPMENT_DIAGNOSTIC_FILES = {
    "eligible_DISC_pairs.json",
    "DISC_ON_solvability.json",
    "lens_positive_readouts.json",
    "positive_control_behavior.json",
}


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical_run(raw, *, root=ROOT):
    """Accept only an explicit run under this repository, on either host OS."""
    root = Path(root).resolve()
    if not isinstance(raw, str) or not raw:
        raise ValueError("Explicit_run_directory_required")
    normalized = raw.replace("\\", "/")
    prefixes = ("/mnt/d/dev/colab/", "D:/dev/colab/", "d:/dev/colab/")
    for prefix in prefixes:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    path = Path(normalized)
    path = path if path.is_absolute() else root / path
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Regular_repository_run_required")
    path = path.resolve()
    if not path.is_relative_to(root / "results/runs") or not path.is_dir():
        raise ValueError("Repository_run_directory_required")
    return path


def safe_member(name):
    path = PurePosixPath(name) if isinstance(name, str) else None
    return bool(
        path
        and name
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and str(path) == name
    )


def verify_full_bundle(run, *, final=False):
    """Equivalent FULL SHA/CRC/member checks, without importing Torch jobs."""
    receipt = read_json(run / "collection_receipt.json")
    collection = read_json(run / "collection_status.json")
    execution = read_json(run / "exec_status.json")
    archive_path = run / "artifacts.zip"
    expected_sha = receipt.get("archive_sha256")
    recorded = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
    exact_owned_run = (recorded["run"].get("name"), recorded["run"].get("job"))
    owned_done_absence = (
        execution.get("done_marker_seen") is False and exact_owned_run in DONE_OPTIONAL_OWN_RUNS
    )
    if (
        collection.get("status") != "collected"
        or collection.get("compute_status") != "validated_complete"
        or receipt.get("scope") != "full"
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or not (execution.get("done_marker_seen") is True or owned_done_absence)
        or execution.get("failure_codes") != []
        or not isinstance(expected_sha, str)
        or SHA.fullmatch(expected_sha) is None
        or execution.get("archive_sha256") != expected_sha
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != archive_path.stat().st_size
        or sha_file(archive_path) != expected_sha
        or receipt.get("not_collected_from_full_manifest", []) != []
    ):
        raise ValueError("Complete_FULL_collection_receipt_required")
    manifest_path = run / "artifacts/artifact_manifest.json"
    manifest = read_json(manifest_path)
    if owned_done_absence and (
        (manifest.get("run_name"), manifest.get("job")) != exact_owned_run
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + exact_owned_run[0]
    ):
        raise ValueError("DONE_absence_exception_requires_exact_owned_remote_job")
    if type(manifest.get("job_returncode")) is not int or manifest["job_returncode"] != 0:
        raise ValueError("Successful_remote_job_manifest_required")
    if manifest.get("remote_run_dir") != collection.get("remote_run_dir"):
        raise ValueError("Exact_remote_job_path_required")
    expected = {}
    for item in manifest.get("files", []):
        name = item.get("name")
        if (
            not safe_member(name)
            or name in expected
            or name == "artifact_manifest.json"
            or type(item.get("size")) is not int
            or item["size"] < 0
            or not isinstance(item.get("sha256"), str)
            or SHA.fullmatch(item["sha256"]) is None
        ):
            raise ValueError("Unique_safe_manifest_members_required")
        expected[name] = item
    values, hashes = {}, {}
    required = FINAL_REQUIRED if final else REQUIRED
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if (
            len(names) != len(set(names))
            or any(not safe_member(n) for n in names)
            or archive.testzip() is not None
            or set(names) != set(expected) | {"artifact_manifest.json"}
            or not required.issubset(names)
            or not final
            and not ({"controls/lens_quality.json", "lens_quality.json"} & set(names))
        ):
            raise ValueError("Exact_complete_FULL_archive_required")
        for name in names:
            local = run / "artifacts" / name
            if any(p.is_symlink() for p in (local, *local.parents)):
                raise ValueError("Regular_local_artifact_required")
            raw = local.read_bytes()
            if archive.read(name) != raw:
                raise ValueError("Local_artifact_differs_from_FULL_archive")
            digest = hashlib.sha256(raw).hexdigest()
            hashes[name] = digest
            if name != "artifact_manifest.json":
                metadata = expected[name]
                if digest != metadata["sha256"] or len(raw) != metadata["size"]:
                    raise ValueError("Every_member_SHA_and_length_required")
            if name in required | {
                "controls/lens_quality.json",
                "lens_quality.json",
                "VALID_interventions.json",
            } | (set() if final else DEVELOPMENT_DIAGNOSTIC_FILES):
                if name.endswith(".json"):
                    proof = receipt.get("json_files", {}).get(name, {})
                    if proof.get("sha256") != digest or proof.get("size") != len(raw):
                        raise ValueError("Matching_JSON_collection_receipt_required")
                    values[name] = json.loads(raw)
    return values, hashes, receipt


def verify_uploaded_dataset(run, summary, *, final=False):
    """Prove the named frozen dataset was in the uploaded source ZIP."""
    upload = read_json(run / "source_upload_receipt.json")
    source = run / "source.zip"
    if (
        upload.get("status") != "verified_complete_source_upload"
        or upload.get("source_sha256") != sha_file(source)
        or upload.get("source_size_bytes") != source.stat().st_size
    ):
        raise ValueError("Verified_source_upload_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
    provenance = config.get("provenance", {})
    dataset_path = summary.get("dataset_path", provenance.get("cohort_path"))
    if not safe_member(dataset_path):
        raise ValueError("Explicit_uploaded_dataset_path_required")
    with zipfile.ZipFile(source) as archive:
        freeze = verify_freeze_uploaded(archive, config) if final else None
        if archive.namelist().count(dataset_path) != 1:
            raise ValueError("Exactly_one_uploaded_dataset_required")
        raw = archive.read(dataset_path)
        if hashlib.sha256(raw).hexdigest() != summary["dataset_sha256"]:
            raise ValueError("Actual_uploaded_dataset_SHA_must_match")
        cases = json.loads(raw).get("cases")
        model_path = config.get("probe", {}).get("model_manifest_path")
        if not safe_member(model_path) or archive.namelist().count(model_path) != 1:
            raise ValueError("Actual_uploaded_model_manifest_required")
        model_raw = archive.read(model_path)
        expected = provenance.get("model_manifest_sha256")
        if expected is not None and hashlib.sha256(model_raw).hexdigest() != expected:
            raise ValueError("Model_manifest_SHA_must_match")
        manifest = json.loads(model_raw)["models"][summary["model_id"]]
        config_path = "experiments/configs/" + config["run"]["name"] + ".toml"
        if (
            archive.namelist().count(config_path) != 1
            or archive.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Exact_uploaded_config_required")
    expected_count, phase, job = (
        (34, "FINAL_TEST", "jlens_generalization_final_20261010")
        if final
        else (
            66,
            "development",
            "jlens_generalization_20261010",
        )
    )
    allowed_splits = {"FINAL_TEST"} if final else {"DISC", "VALID"}
    if (
        not isinstance(cases, list)
        or len(cases) != expected_count
        or any(c.get("split") not in allowed_splits for c in cases)
        or len({c.get("case_id") for c in cases}) != expected_count
        or config["run"].get("job")
        not in ({job} if final else {job, "jlens_generalization_v2_20261010"})
        or config["model"].get("id") != summary["model_id"]
        or config["probe"].get("phase", "development") != phase
        or config["probe"].get("dataset_sha256") != summary["dataset_sha256"]
        or config["model"].get("revision") != manifest["revision"]
    ):
        raise ValueError("Exact_frozen_case_phase_config_inventory_required")
    return dataset_path, cases, config, manifest, freeze


def verify_freeze_uploaded(archive, config):
    """Check all eight frozen policy/vector files before touching TEST data."""
    probe = config["probe"]
    path = probe.get("global_freeze_path")
    if not safe_member(path) or archive.namelist().count(path) != 1:
        raise ValueError("Uploaded_global_policy_freeze_required")
    raw = archive.read(path)
    if hashlib.sha256(raw).hexdigest() != probe.get("global_freeze_sha256"):
        raise ValueError("Global_freeze_SHA_must_match")
    freeze = json.loads(raw)
    if freeze.get("passed") is not True or set(freeze.get("models", {})) != set(MODELS):
        raise ValueError("Exactly_four_frozen_model_policies_required")
    stamp = datetime.fromisoformat(freeze["frozen_at_utc"].replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Aware_global_freeze_timestamp_required")
    for model_id, item in freeze["models"].items():
        for kind in ("policy", "candidate"):
            member = item.get(kind + "_path")
            digest = item.get(kind + "_sha256")
            if (
                not safe_member(member)
                or archive.namelist().count(member) != 1
                or not isinstance(digest, str)
                or SHA.fullmatch(digest) is None
                or hashlib.sha256(archive.read(member)).hexdigest() != digest
            ):
                raise ValueError("All_eight_uploaded_frozen_files_SHA_required")
        policy = json.loads(archive.read(item["policy_path"]))
        if (
            policy.get("model_id") != model_id
            or policy.get("FINAL_TEST_opened") is not False
            or policy.get("frozen_candidate_sha256") != item["candidate_sha256"]
            or policy.get("status")
            not in {
                "frozen_safe_development_policy",
                "frozen_identity_no_safe_candidate",
            }
        ):
            raise ValueError("Each_model_deployment_policy_must_be_sealed")
    return freeze


def numeric_text(raw):
    text = raw.strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(marker):
                text = text[: -len(marker)].strip()
                break
        else:
            return text


def numeric_label(raw, correct, lure):
    text = numeric_text(raw)
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text) is None:
        return "invalid"
    try:
        value = Decimal(text)
        if value == Decimal(correct):
            return "correct"
        if value == Decimal(lure):
            return "lure"
        return "other"
    except InvalidOperation as exc:
        raise ValueError("Finite_decimal_labels_required") from exc


def audit_native_row(row, case, model_id):
    for key in (
        "case_id",
        "pair_id",
        "semantic_lineage",
        "split",
        "condition",
        "question",
        "correct_answer",
        "lure_answer",
        "primary_type",
        "semantic_regions",
    ):
        if key in case and row.get(key) != case[key]:
            raise ValueError("Actual_case_metadata_must_match_uploaded_inventory")
    raw = row.get("raw_text")
    if (
        not isinstance(raw, str)
        or row.get("model_id") != model_id
        or row.get("enable_thinking") is not False
        or row.get("seed") != 42
        or row.get("reasoning_tokens") != 0
        or row.get("generation_calls") != 1
        or row.get("generation_reused_noop") is not False
        or row.get("use_cache") is not True
        or row.get("max_retries") != 0
        or row.get("prompt") != case["question"] + " Give one number only.\nAnswer:"
    ):
        raise ValueError("Exactly_once_native_OFF_greedy_baseline_required")
    policy = row.get("effective_generation_policy", {})
    expected = {
        "mode": "greedy",
        "do_sample": False,
        "num_beams": 1,
        "seed": 42,
        "max_new_tokens": 64,
        "enable_thinking": False,
        "use_cache": True,
        "max_retries": 0,
        "sampling_parameters_applied": False,
        "head_dtype": "torch.bfloat16",
    }
    if policy != expected:
        raise ValueError("Exact_native_OFF64_policy_required")
    generated, prompt, eos = (
        row.get(k)
        for k in (
            "generated_token_ids",
            "prompt_token_ids",
            "eos_token_ids",
        )
    )
    if (
        any(not isinstance(v, list) or not v for v in (generated, prompt, eos))
        or any(type(v) is not int for values in (generated, prompt, eos) for v in values)
        or not 1 <= len(generated) <= 64
        or row.get("output_tokens") != len(generated)
        or row.get("input_tokens") != len(prompt)
        or any(t in eos for t in generated[:-1])
        or row.get("decoded_generated_text") != raw
    ):
        raise ValueError("Exact_native_sequence_metadata_required")
    ended = generated[-1] in eos
    truncated = len(generated) == 64 and not ended
    if row.get("ended_with_eos") is not ended or row.get("hit_max_tokens") is not truncated:
        raise ValueError("Actual_EOS_and_truncation_must_match")
    protocol_ok = not any(marker in raw for marker in ("<think>", "</think>"))
    protocol_ok = protocol_ok and not str(row.get("thinking", "")).strip()
    label = numeric_label(raw, case["correct_answer"], case["lure_answer"])
    if truncated:
        status, effective = "truncated", "truncated"
    elif not protocol_ok:
        status, effective = "invalid_protocol", "invalid"
    elif label == "invalid":
        status, effective = "invalid_format", "invalid"
    else:
        status, effective = "completed", label
    required = {
        "thinking_protocol_ok": protocol_ok,
        "strict_numeric_output": label != "invalid",
        "answer_label": effective,
        "evaluation_label": effective,
        "scoring_status": status,
        "valid_complete_answer": status == "completed",
        "strict_final_label": "other" if label == "invalid" else label,
        "scored_text": raw,
        "numeric_scoring_text": raw,
    }
    if any(type(row.get(k)) is not type(v) or row.get(k) != v for k, v in required.items()):
        raise ValueError("Exact_whole_numeric_answer_scoring_required")
    if (
        type(row.get("elapsed_seconds")) not in {float, int}
        or not math.isfinite(row["elapsed_seconds"])
        or row["elapsed_seconds"] < 0
    ):
        raise ValueError("Finite_native_generation_timing_required")
    logits = row.get("first_head_logits", {})
    if (
        logits.get("capture_count") != 1
        or logits.get("head_logits_dtype") != "torch.bfloat16"
        or row.get("first_head_input_capture_count") != 1
        or not SHA.fullmatch(row.get("first_head_input_sha256", ""))
        or any(
            type(logits.get(k)) not in {float, int} or not math.isfinite(logits[k])
            for k in (
                "correct_first_logit",
                "lure_first_logit",
                "global_max_logit",
            )
        )
        or logits.get("lure_minus_correct_first_logit")
        != (logits["lure_first_logit"] - logits["correct_first_logit"])
    ):
        raise ValueError("Actual_BF16_first_head_metadata_required")


def audit_science(values, hashes, cases, config, manifest):
    summary, native = values["summary.json"], values["native_proof.json"]
    identities, policy = values["identity_checks.json"], values["policy.json"]
    candidates = values["candidates.json"]
    rows = rows_from(values["development.json"])
    if (
        summary.get("status") != "completed_development_FINAL_TEST_sealed"
        or summary.get("FINAL_TEST_opened") is not False
        or summary.get("failure") is not None
        or summary.get("n_cases") != 66
        or summary.get("native_BF16_head_preserved") is not True
        or summary.get("all_layers_captured") != list(range(manifest["num_hidden_layers"]))
        or len(rows) != 66
        or len({r.get("case_id") for r in rows}) != 66
        or {r.get("case_id") for r in rows} != {c["case_id"] for c in cases}
    ):
        raise ValueError("Completed66_development_inventory_required")
    by_id = {c["case_id"]: c for c in cases}
    for row in rows:
        audit_native_row(row, by_id[row["case_id"]], summary["model_id"])
    if summary.get("development_baseline") != {
        "generated": 66,
        "correct": sum(r["answer_label"] == "correct" for r in rows),
    }:
        raise ValueError("Exact_development_summary_recount_required")
    for key, value in {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "model_eval": True,
        "parameters_frozen": True,
        "quantization_applied": False,
        "CPU_or_disk_offload": False,
        "whole_weight_continuity_checked": True,
        "whole_weight_continuity_passed": True,
    }.items():
        if type(native.get(key)) is not type(value) or native[key] != value:
            raise ValueError("Native_pinned_full_BF16_continuity_proof_required")
    if native.get("initial_weight_snapshot") != native.get(
        "final_weight_snapshot"
    ) or not isinstance(native.get("initial_weight_snapshot"), dict):
        raise ValueError("Identical_whole_weight_snapshots_required")
    checks = identities.get("checks")
    if (
        identities.get("passed") is not True
        or not isinstance(checks, list)
        or any(r.get("passed") is not True for r in checks)
        or native.get("identity_check_count") != len(checks)
        or not isinstance(candidates, list)
        or policy.get("model_id") != summary["model_id"]
        or policy.get("FINAL_TEST_opened") is not False
        or policy.get("recipient_condition_routing") is not False
        or policy.get("gold_directed_recipient_rule") is not False
        or policy.get("token_rule") != "last_actual_native_prefill_only"
        or policy.get("status")
        not in {
            "frozen_safe_development_policy",
            "frozen_identity_no_safe_candidate",
        }
        or hashes.get("frozen_candidate.pt") != policy.get("frozen_candidate_sha256")
        or "frozen_candidate.pt" not in hashes
    ):
        raise ValueError("Explicit_frozen_policy_and_identity_proof_required")
    chosen = policy.get("chosen")
    audit_validation(
        candidates, values.get("VALID_interventions.json", []), rows, cases, summary["model_id"]
    )
    if policy["status"] == "frozen_identity_no_safe_candidate":
        if chosen is not None or any(r.get("eligible") is True for r in candidates):
            raise ValueError("Identity_policy_requires_no_safe_candidate")
    elif (
        not isinstance(chosen, dict)
        or chosen not in candidates
        or chosen.get("eligible") is not True
    ):
        raise ValueError("Safe_policy_requires_actual_VALID_candidate")
    return rows


def audit_validation(candidates, interventions, baselines, cases, model_id):
    valid = {c["case_id"] for c in cases if c["split"] == "VALID"}
    by_id, before = ({c["case_id"]: c for c in cases}, {r["case_id"]: r for r in baselines})
    grouped = defaultdict(list)
    for row in interventions:
        if row.get("case_id") not in valid or row.get("alpha") not in (0.25, 0.5, 1.0):
            raise ValueError("VALID_only_prespecified_doses_required")
        audit_native_row(row, by_id[row["case_id"]], model_id)
        grouped[(row.get("candidate_id"), row["alpha"])].append(row)
    seen = set()
    for candidate in candidates:
        key = candidate.get("candidate_id"), candidate.get("alpha")
        measured = grouped.get(key, [])
        if key in seen or len(measured) != len(valid) or {r["case_id"] for r in measured} != valid:
            raise ValueError("Whole_unique_VALID_candidate_matrix_required")
        seen.add(key)
        repairs = sum(
            before[r["case_id"]]["answer_label"] != "correct" and r["answer_label"] == "correct"
            for r in measured
        )
        harms = sum(
            before[r["case_id"]]["answer_label"] == "correct" and r["answer_label"] != "correct"
            for r in measured
        )
        safe_harm = sum(
            before[r["case_id"]]["answer_label"] == "correct" and r["answer_label"] != "correct"
            for r in measured
            if r["condition"] != "trap"
        )
        expected = {
            "n": len(valid),
            "repairs": repairs,
            "harms": harms,
            "nontrap_correct_harms": safe_harm,
            "eligible": repairs - harms >= 1 and safe_harm == 0,
        }
        if any(
            type(candidate.get(k)) is not type(v) or candidate[k] != v for k, v in expected.items()
        ):
            raise ValueError("VALID_repair_harm_recount_must_match")
    if set(grouped) != seen:
        raise ValueError("Every_VALID_candidate_must_be_reported")


def final_metrics(rows):
    """Keep unavailable rows and compare only the same physically run cases."""
    baseline = {r["case_id"]: r for r in rows if r.get("arm") == "baseline"}
    arms = defaultdict(list)
    for row in rows:
        arms[row["arm"]].append(row)
    metrics = []
    for arm, selected in sorted(arms.items()):
        measured = [r for r in selected if r.get("status") != "unavailable"]
        correct = sum(r["answer_label"] == "correct" for r in measured)
        repair_opportunities = sum(
            baseline[r["case_id"]]["answer_label"] != "correct" for r in measured
        )
        harm_opportunities = len(measured) - repair_opportunities
        repairs = sum(
            baseline[r["case_id"]]["answer_label"] != "correct" and r["answer_label"] == "correct"
            for r in measured
        )
        harms = sum(
            baseline[r["case_id"]]["answer_label"] == "correct" and r["answer_label"] != "correct"
            for r in measured
        )
        families = defaultdict(list)
        for row in measured:
            if row["condition"] != "ordinary":
                families[row["semantic_lineage"]].append(
                    int(row["answer_label"] == "correct")
                    - int(baseline[row["case_id"]]["answer_label"] == "correct")
                )
        conditions = []
        for condition in sorted({r["condition"] for r in selected}):
            subset = [r for r in measured if r["condition"] == condition]
            labels = Counter(answer_category(r) for r in subset)
            conditions.append({"condition": condition, "available": len(subset), **dict(labels)})
        metrics.append(
            {
                "arm": arm,
                "planned": len(selected),
                "available": len(measured),
                "unavailable": len(selected) - len(measured),
                "correct": correct if measured else None,
                "accuracy": correct / len(measured) if measured else None,
                "complete_same_case_comparison": len(measured) == len(baseline),
                "repairs": repairs if measured else None,
                "repair_opportunities": repair_opportunities,
                "harms": harms if measured else None,
                "harm_opportunities": harm_opportunities,
                "net_correct_gain": repairs - harms if len(measured) == len(baseline) else None,
                "family_macro_accuracy_delta": statistics.mean(
                    statistics.mean(scores) for scores in families.values()
                )
                if families and len(measured) == len(baseline)
                else None,
                "family_count": len(families),
                "condition_counts": conditions,
                "uncertainty": "two_heldout_families_exploratory_not_significance_claim",
            }
        )
    return metrics


def audit_final_science(values, hashes, cases, config, manifest, freeze):
    summary, native = values["summary.json"], values["native_proof.json"]
    identities, policy = values["identity_checks.json"], values["policy.json"]
    receipt = values["global_freeze_receipt.json"]
    own = freeze["models"][summary["model_id"]]
    identity_only = policy.get("chosen") is None
    arms = (
        {"baseline", "identity"}
        if identity_only
        else {
            "baseline",
            "identity",
            "frozen_policy",
            *(f"random_direction_seed{seed}" for seed in range(19101, 19106)),
        }
    )
    wanted_status = (
        "completed_FINAL_TEST_identity_only"
        if identity_only
        else ("completed_FINAL_TEST_frozen_policy")
    )
    if (
        summary.get("status") != wanted_status
        or summary.get("phase") != "FINAL_TEST"
        or summary.get("failure") is not None
        or summary.get("n_cases") != 34
        or summary.get("FINAL_TEST_opened") is not True
        or summary.get("global_freeze_barrier_passed") is not True
        or summary.get("global_freeze_sha256") != config["probe"]["global_freeze_sha256"]
        or hashes["policy.json"] != own["policy_sha256"]
        or policy.get("model_id") != summary["model_id"]
        or receipt.get("passed") is not True
        or receipt.get("verified_before_FINAL_TEST") is not True
        or receipt.get("freeze_manifest_sha256") != config["probe"]["global_freeze_sha256"]
        or receipt.get("all_four_policy_and_candidate_files_verified_before_TEST_asset_read")
        is not True
        or len(receipt.get("models", [])) != 4
        or {r.get("model_id") for r in receipt["models"]} != set(MODELS)
        or values["model_manifest.json"] != manifest
        or values["config_snapshot.json"] != config
    ):
        raise ValueError("Frozen_complete_FINAL_TEST_identity_and_global_barrier_required")
    for record in receipt["models"]:
        expected_files = freeze["models"][record["model_id"]]
        if (
            any(record.get(k) != v for k, v in expected_files.items())
            or record.get("policy_sha256_verified") is not True
            or record.get("candidate_sha256_verified") is not True
            or record.get("FINAL_TEST_opened") is not False
        ):
            raise ValueError("Every_final_freeze_receipt_must_match_uploaded_files")
    for key, expected in {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "model_eval": True,
        "parameters_frozen": True,
        "quantization_applied": False,
        "CPU_or_disk_offload": False,
        "whole_weight_continuity_checked": True,
        "whole_weight_continuity_passed": True,
        "hooks_restored": True,
        "global_policy_freeze_verified_before_TEST": True,
        "identity_check_count": 34,
    }.items():
        if type(native.get(key)) is not type(expected) or native[key] != expected:
            raise ValueError("FINAL_native_BF16_continuity_proof_required")
    if not native.get("initial_weight_snapshot") or native["initial_weight_snapshot"] != native.get(
        "final_weight_snapshot"
    ):
        raise ValueError("FINAL_whole_weight_snapshot_must_match")
    if (
        identities.get("passed") is not True
        or len(identities.get("checks", [])) != 34
        or any(r.get("passed") is not True for r in identities["checks"])
    ):
        raise ValueError("Exactly34_actual_identity_checks_required")
    rows = values["final.json"]
    lookup = {c["case_id"]: c for c in cases}
    keys = [(r.get("case_id"), r.get("arm")) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {(cid, arm) for cid in lookup for arm in arms}:
        raise ValueError("Whole_same34_unique_FINAL_arm_matrix_required")
    baseline = {r["case_id"]: r for r in rows if r.get("arm") == "baseline"}
    policy_rows = {r["case_id"]: r for r in rows if r.get("arm") == "frozen_policy"}
    for row in rows:
        if row.get("status") == "unavailable":
            if (
                not row["arm"].startswith("random_direction_seed")
                or row.get("generation_calls") != 0
                or not isinstance(row.get("reason"), str)
                or row.get("answer_label") != "unavailable"
            ):
                raise ValueError("Unavailable_RD_must_not_be_a_generated_answer")
            continue
        audit_native_row(row, lookup[row["case_id"]], summary["model_id"])
        if row["arm"] == "baseline":
            continue
        if (
            row.get("physical_prefill_hook_calls") != 1
            or row.get("actual_post_observer_calls") != 1
            or row.get("actual_BF16_replacement_verified") is not True
            or row.get("hooks_restored") is not True
            or any(
                not SHA.fullmatch(row.get(k, ""))
                for k in (
                    "actual_pre_sha256",
                    "requested_post_sha256",
                    "observed_post_sha256",
                )
            )
            or row["requested_post_sha256"] != row["observed_post_sha256"]
            or type(row.get("actual_BF16_edit_l2")) not in {float, int}
            or not math.isfinite(row["actual_BF16_edit_l2"])
            or row["actual_BF16_edit_l2"] < 0
        ):
            raise ValueError("Actual_FINAL_physical_BF16_edit_proof_required")
        if row["arm"] == "identity":
            before = baseline[row["case_id"]]
            if (
                any(
                    row[k] != before[k]
                    for k in (
                        "prompt_token_ids",
                        "generated_token_ids",
                        "raw_text",
                        "first_head_logits",
                        "first_head_input_sha256",
                    )
                )
                or row["actual_pre_sha256"] != row["observed_post_sha256"]
                or row["actual_BF16_edit_l2"] != 0
                or row.get("edit_noop") is not True
            ):
                raise ValueError("Physical_identity_must_replay_actual_baseline")
        elif row["arm"].startswith("random_direction_seed"):
            target = policy_rows[row["case_id"]]["actual_BF16_edit_l2"]
            if target <= 0 or abs(row["actual_BF16_edit_l2"] - target) / target > 0.02:
                raise ValueError("Own_candidate_BF16_norm_matched_RD_required")
    if (
        summary.get("planned_condition_slots") != len(keys)
        or summary.get("ledger_slots") != len(keys)
        or summary.get("actual_generations") != sum(r.get("generation_calls", 0) for r in rows)
        or summary.get("unavailable_slots") != sum(r.get("status") == "unavailable" for r in rows)
        or summary.get("aliased_generations") != 0
    ):
        raise ValueError("Exact_FINAL_slot_and_actual_generation_recount_required")
    return rows


def rows_from(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("rows", "baselines", "development_baseline", "cases"):
            if isinstance(value.get(key), list):
                return value[key]
    raise ValueError("Explicit_development_rows_required")


def answer_category(row):
    if "answer_label" in row:
        return {
            "correct": "correct",
            "lure": "designated_lure",
            "other": "OTHER",
            "invalid": "invalid",
            "truncated": "truncated",
        }.get(row["answer_label"], "unavailable")
    answer = row.get("answer", row.get("parsed_answer"))
    correct = row.get("correct_answer")
    lure = row.get("lure_answer")
    status = row.get("status")
    if status in {"unavailable", "pending", "failed"}:
        return "unavailable"
    if row.get("hit_max_tokens") is True or row.get("truncated") is True:
        return "truncated"
    if answer is None or row.get("valid_complete_answer") is False:
        return "invalid"
    if correct is not None and str(answer).strip() == str(correct).strip():
        return "correct"
    if lure is not None and str(answer).strip() == str(lure).strip():
        return "designated_lure"
    return "OTHER"


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Typed_case_rows_required")
        split = row.get("split", row.get("partition"))
        if split not in {"DISC", "VALID"}:
            raise ValueError("Development_report_must_not_open_FINAL_TEST")
        if row.get("arm", "baseline") not in {"baseline", "OFF", "native_OFF"}:
            continue
        groups[(split, row.get("condition", "unspecified"))].append(row)
    result = []
    for (split, condition), selected in sorted(groups.items()):
        ids = [r.get("case_id", r.get("id")) for r in selected]
        if None in ids or len(set(ids)) != len(ids):
            raise ValueError("Unique_case_identifiers_required")
        categories = Counter(answer_category(row) for row in selected)
        available = len(selected) - categories["unavailable"]
        timings = [
            r["elapsed_seconds"]
            for r in selected
            if type(r.get("elapsed_seconds")) in {int, float}
            and math.isfinite(r["elapsed_seconds"])
            and r["elapsed_seconds"] >= 0
        ]
        result.append(
            {
                "split": split,
                "condition": condition,
                "planned": len(selected),
                "available": available,
                "correct": categories["correct"],
                "accuracy": categories["correct"] / available if available else None,
                "designated_lure": categories["designated_lure"],
                "OTHER": categories["OTHER"],
                "invalid": categories["invalid"],
                "truncated": categories["truncated"],
                "unavailable": categories["unavailable"],
                "median_seconds": statistics.median(timings) if timings else None,
                "timing_rows": len(timings),
            }
        )
    return result


def explicit_pass(proof):
    if not isinstance(proof, dict):
        return False
    return any(
        proof.get(key) is True
        for key in (
            "passed",
            "native_identity_pass",
            "native_identity_verified",
            "all_passed",
            "all_identity_checks_passed",
            "weights_unchanged",
        )
    )


def final_barrier_passed(state):
    barrier = state.get("global_freeze_barrier", {})
    policies = barrier.get("policies_sha256", {}) if isinstance(barrier, dict) else {}
    return bool(
        isinstance(barrier, dict)
        and barrier.get("passed") is True
        and set(policies) == set(MODELS)
        and all(isinstance(v, str) and SHA.fullmatch(v) for v in policies.values())
        and isinstance(barrier.get("frozen_at_utc"), str)
    )


def lens_diagnostics(values, config, run):
    """Recount independent paired controls, not layers, regions or replicas."""
    quality = values.get("controls/lens_quality.json", values.get("lens_quality.json"))
    path = config["probe"].get("controls_path")
    expected_sha = config["probe"].get("controls_sha256")
    if (
        not safe_member(path)
        or not isinstance(expected_sha, str)
        or not SHA.fullmatch(expected_sha)
    ):
        raise ValueError("Frozen_positive_control_source_required")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.namelist().count(path) != 1:
            raise ValueError("Exactly_one_frozen_control_inventory_required")
        raw = archive.read(path)
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Frozen_positive_control_source_SHA_required")
    controls = rows_from(json.loads(raw))
    paired = defaultdict(set)
    for row in controls:
        paired[row["pair_id"]].add(row["case_id"])
    if len(controls) != 24 or len(paired) != 12 or any(len(v) != 2 for v in paired.values()):
        raise ValueError("Twelve_independent_positive_control_pairs_required")
    result = {
        "planned_independent_pairs": len(paired),
        "planned_control_cases": len(controls),
        "min_complete_pairs_prespecified": 8,
        "source_sha256": expected_sha,
        "gate_status": None,
        "usable_pair_count_range": None,
        "usable_pair_ids": None,
        "excluded_pair_ids": None,
        "layers": [],
        "posthoc_diagnostic_examples": [],
        "counts_are_independent_pairs_not_regions_or_layers": True,
        "causal_or_trap_mechanism_proof": False,
    }
    if quality.get("status") == "unavailable":
        result.update(
            gate_status="unmeasured_published_classic_lens_unavailable",
            reason=quality.get("reason"),
            interpretation_ko="공개된 동일 모델의 기본 J-Lens가 없어 미측정입니다. "
            "렌즈 성능이 나쁘다는 결과가 아닙니다.",
        )
        return result
    records = values.get("lens_positive_readouts.json")
    if not isinstance(records, list) or not isinstance(quality.get("layers"), list):
        raise ValueError("Actual_positive_control_readouts_required")
    by_layer = defaultdict(list)
    exclusions = defaultdict(set)
    for row in records:
        if row.get("pair_id") not in paired or row.get("case_id") not in paired[row["pair_id"]]:
            raise ValueError("Control_readout_must_match_frozen_inventory")
        if row.get("available") is False:
            exclusions[row["pair_id"]].add(row.get("reason", "unspecified"))
        elif row.get("available") is True and row.get("region") == "probe_region":
            by_layer[row["layer"]].append(row)
    layer_results, pair_sets = [], []
    for recorded in quality["layers"]:
        layer = recorded["layer"]
        selected = by_layer[layer]
        grouped = defaultdict(list)
        for row in selected:
            grouped[row["pair_id"]].append(row)
        complete = {
            pair: rows
            for pair, rows in grouped.items()
            if len(rows) == 2 and {r["case_id"] for r in rows} == paired[pair]
        }
        result_row = {
            "layer": layer,
            "n": len(selected),
            "complete_paired_units": len(complete),
            "jlens_correct_contrast": sum(r["j_expected_minus_foil"] > 0 for r in selected),
            "ordinary_correct_contrast": sum(
                r["ordinary_expected_minus_foil"] > 0 for r in selected
            ),
            "jlens_both_correct_pairs": sum(
                all(r["j_expected_minus_foil"] > 0 for r in rows) for rows in complete.values()
            ),
            "ordinary_both_correct_pairs": sum(
                all(r["ordinary_expected_minus_foil"] > 0 for r in rows)
                for rows in complete.values()
            ),
        }
        if any(recorded.get(k) != v for k, v in result_row.items()):
            raise ValueError("Actual_paired_control_recount_must_match_quality_artifact")
        result_row["coverage_sufficient"] = len(complete) >= 8
        result_row["eligible"] = recorded["eligible"]
        layer_results.append(result_row)
        pair_sets.append(set(complete))
    if not layer_results:
        raise ValueError("Available_lens_requires_actual_control_layers")
    counts = [row["complete_paired_units"] for row in layer_results]
    all_usable = set.union(*pair_sets)
    result.update(
        layers=layer_results,
        usable_pair_count_range=[min(counts), max(counts)],
        usable_pair_ids=sorted(all_usable),
        excluded_pair_ids=sorted(set(paired) - all_usable),
        excluded_pair_reasons={k: sorted(v) for k, v in sorted(exclusions.items())},
        gate_status="insufficient_independent_control_coverage"
        if max(counts) < 8
        else "passed"
        if quality.get("passed") is True
        else "coverage_sufficient_read_quality_not_passed",
        interpretation_ko=(
            "사용 가능한 대조쌍이 사전 기준보다 적어 품질 검증을 판정할 수 없습니다. "
            "J-Lens가 나쁘다는 결론이 아닙니다."
        )
        if max(counts) < 8
        else (
            "대조쌍 수와 읽기 성능을 구분했습니다. "
            "통과 여부는 함정의 원인이나 스티어링 효과를 증명하지 않습니다."
        ),
    )
    if config["model"]["id"] == "Qwen/Qwen3.5-27B":
        layer32 = next((row for row in layer_results if row["layer"] == 32), None)
        if layer32:
            result["posthoc_diagnostic_examples"].append(
                dict(
                    layer32,
                    selection="posthoc_example_after_inspecting_all_layers_not_prespecified_winner",
                    interpretation_ko="전체 층을 본 뒤 고른 참고 사례: 0부터 센 32층에서 "
                    f"J-Lens {layer32['jlens_both_correct_pairs']}/"
                    f"{layer32['complete_paired_units']}쌍, "
                    f"기본 읽기 {layer32['ordinary_both_correct_pairs']}/"
                    f"{layer32['complete_paired_units']}쌍. "
                    "사후 선택한 소수 대조쌍이며 원인이나 우수성을 입증하지 않습니다.",
                )
            )
    return result


def phenotype_diagnostics(rows, values, policy):
    """Count paired OFF phenotypes; bounded ON failures remain inconclusive."""
    groups, families = defaultdict(dict), defaultdict(list)
    for row in rows:
        if row.get("condition") in {"trap", "clean", "counterfactual"}:
            groups[(row["split"], row["pair_id"])][row["condition"]] = row
            families[(row["split"], row["semantic_lineage"], row["condition"])].append(row)
    pair_counts, pre_on = [], {}
    for split in ("DISC", "VALID"):
        units = [unit for (s, _), unit in groups.items() if s == split]
        if any(set(unit) != {"trap", "clean", "counterfactual"} for unit in units):
            raise ValueError("Complete_trap_clean_counterfactual_inventory_required")
        outcomes = Counter()
        errors = Counter()
        for unit in units:
            trap, clean = unit["trap"], unit["clean"]
            t, c = answer_category(trap) == "correct", answer_category(clean) == "correct"
            outcomes[
                "both_correct"
                if t and c
                else "both_wrong"
                if not t and not c
                else "trap_correct_clean_wrong"
                if t
                else "trap_wrong_clean_correct"
            ] += 1
            if not t and c:
                errors[answer_category(trap)] += 1
                if split == "DISC":
                    pre_on[trap["case_id"]] = trap
        pair_counts.append(
            dict(
                split=split,
                scenario_pairs=len(units),
                **{
                    k: outcomes[k]
                    for k in (
                        "both_correct",
                        "both_wrong",
                        "trap_correct_clean_wrong",
                        "trap_wrong_clean_correct",
                    )
                },
                trap_wrong_clean_correct_error_strata=dict(errors),
            )
        )
    on_rows = values.get("DISC_ON_solvability.json")
    eligible = values.get("eligible_DISC_pairs.json")
    if not isinstance(on_rows, list) or not isinstance(eligible, list):
        raise ValueError("Measured_DISC_ON_and_eligibility_artifacts_required")
    attempts = defaultdict(list)
    for row in on_rows:
        cid = row.get("case_id")
        generation = row.get("effective_generation_policy", {})
        generated, eos = row.get("generated_token_ids"), row.get("eos_token_ids")
        if (
            cid not in pre_on
            or row.get("split") != "DISC"
            or row.get("enable_thinking") is not True
            or row.get("generation_calls") != 1
            or generation.get("mode") != "greedy"
            or generation.get("do_sample") is not False
            or generation.get("max_new_tokens") not in {1024, 2048}
            or not isinstance(generated, list)
            or not generated
            or not isinstance(eos, list)
            or not eos
            or row.get("output_tokens") != len(generated)
        ):
            raise ValueError("Actual_bounded_DISC_only_ON_attempt_required")
        truncated = len(generated) == generation["max_new_tokens"] and generated[-1] not in eos
        if row.get("hit_max_tokens") is not truncated:
            raise ValueError("Exact_ON_sequence_truncation_required")
        completed_correct = False
        if row.get("valid_complete_answer") is True:
            raw = row.get("raw_text", "")
            if raw.count("</think>") != 1:
                raise ValueError("Completed_ON_final_answer_boundary_required")
            label = numeric_label(
                raw.split("</think>", 1)[1], row["correct_answer"], row["lure_answer"]
            )
            if label != row.get("evaluation_label") or label != row.get("answer_label"):
                raise ValueError("Exact_completed_ON_numeric_label_required")
            completed_correct = label == "correct"
        attempts[cid].append(
            {
                "budget": generation["max_new_tokens"],
                "output_tokens": row["output_tokens"],
                "truncated": truncated,
                "completed_correct": completed_correct,
                "valid_complete_answer": row.get("valid_complete_answer"),
                "elapsed_seconds": row.get("elapsed_seconds"),
            }
        )
    completed = {
        cid for cid, attempt in attempts.items() if any(r["completed_correct"] for r in attempt)
    }
    if {r.get("trap") for r in eligible} != completed:
        raise ValueError("Eligible_DISC_pairs_must_match_completed_correct_ON")
    qualified_families = sorted({pre_on[cid]["semantic_lineage"] for cid in completed})
    if policy.get("n_eligible_families") != len(qualified_families):
        raise ValueError("Policy_eligible_family_count_must_match_phenotype")
    return {
        "paired_OFF_counts": pair_counts,
        "scenario_pairs_are_not_independent_families": True,
        "DISC_trap_wrong_clean_correct_before_ON": len(pre_on),
        "DISC_finished_correct_ON_pairs": len(completed),
        "DISC_ON_incomplete_or_unconfirmed_pairs": len(pre_on) - len(completed),
        "DISC_ON_actual_generation_calls": len(on_rows),
        "DISC_qualified_families": qualified_families,
        "minimum_DISC_families_prespecified": 2,
        "shared_feature_family_coverage_sufficient": len(qualified_families) >= 2,
        "causal_and_SAE_screen_status": "skipped_insufficient_qualified_DISC_families"
        if len(qualified_families) < 2
        else "inspect_measured_causal_and_SAE_artifacts",
        "causal_and_SAE_screen_interpretation_ko": (
            "발견용 적격 문제군이 두 개 미만이어서 "
            "인과 개입·SAE 공유 특징 탐색을 실행하지 않았습니다. "
            "효과가 0이라는 측정 결과가 아닙니다."
        )
        if len(qualified_families) < 2
        else "발견용 문제군 수를 충족했습니다. 실제 개입 기록을 별도 확인해야 합니다.",
        "ON_attempts_by_case": dict(attempts),
        "family_condition_counts": [
            {
                "split": split,
                "semantic_lineage": family,
                "condition": condition,
                "correct": sum(answer_category(r) == "correct" for r in selected),
                "available": len(selected),
                "answer_categories": dict(Counter(answer_category(r) for r in selected)),
            }
            for (split, family, condition), selected in sorted(families.items())
        ],
        "clean_interpretation_ko": "clean은 사실을 유지하고 문장 순서만 바꾼 대조문항입니다. "
        "쉬운 문제로 검증된 것이 아니므로 "
        "clean 오답을 모델의 근본적 풀이 불가능으로 해석하지 않습니다.",
        "ON_interpretation_ko": "예산 내 답이 끝나지 않은 경우는 미확인입니다. "
        "생각 부분에 정답이 보이더라도 완성된 답으로 세지 않으며, 풀 수 없다는 뜻도 아닙니다.",
    }


def timing_diagnostics(rows, values):
    timings = values["timings.json"]
    off = [r["elapsed_seconds"] for r in rows]
    total = sum(off)
    if not math.isclose(total, timings["development_OFF_seconds"], rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Actual_OFF_timings_must_match_measured_total")
    return {
        "measured_native_job_seconds": timings.get("total_seconds"),
        "measured_native_job_excludes_bootstrap_collection_and_queue": True,
        "end_to_end_seconds": None,
        "model_download_load_and_verification_seconds": timings.get(
            "model_load_and_verification_seconds"
        ),
        "OFF_case_count": len(off),
        "OFF_total_generation_seconds": total,
        "OFF_median_generation_seconds": statistics.median(off),
        "ON_generation_seconds": timings.get("DISC_reasoning_generation_seconds"),
        "ON_actual_generation_calls": len(values.get("DISC_ON_solvability.json", [])),
        "lens_download_load_verify_seconds": timings.get(
            "published_lens_download_load_verify_seconds"
        ),
        "lens_positive_readout_seconds": timings.get("positive_controls_lens_readout_seconds"),
        "lens_development_answer_map_seconds": timings.get(
            "development_all_layer_answer_map_seconds"
        ),
        "interpretation_ko": "모델 다운로드·적재·검증과 긴 추론 출력이 주요 대기 요인입니다. "
        "OFF 문항당 생성 시간과 GPU 작업 내부 총시간을 분리했으며, "
        "부팅·설치·큐 대기·파일 회수는 포함하지 않았습니다.",
    }


def audit_job(job_id, job, state, *, root=ROOT):
    model_id = job.get("model_id")
    if model_id is None and isinstance(job.get("config"), str):
        config_path = (root / job["config"]).resolve()
        if config_path.is_relative_to(root / "experiments/configs") and config_path.is_file():
            model_id = tomllib.loads(config_path.read_text(encoding="utf-8"))["model"]["id"]
    entry = {
        "job_id": job_id,
        "model_id": model_id,
        "scheduler_status": job.get("status", "unknown"),
        "report_status": "pending_or_unavailable",
        "FULL_verified": False,
        "native_proof_verified": False,
        "development_counts": None,
    }
    if not job.get("run_dir"):
        return entry
    try:
        run = canonical_run(job["run_dir"], root=root)
        recorded_config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
        final = recorded_config["run"].get("job") == "jlens_generalization_final_20261010"
        final_inputs = None
        if final:
            final_inputs = verify_uploaded_dataset(
                run,
                {
                    "model_id": recorded_config["model"]["id"],
                    "dataset_path": recorded_config["probe"]["dataset_path"],
                    "dataset_sha256": recorded_config["probe"]["dataset_sha256"],
                },
                final=True,
            )
        values, hashes, receipt = verify_full_bundle(run, final=final)
        summary = values["summary.json"]
        if not isinstance(summary, dict) or summary.get("model_id") not in MODELS:
            raise ValueError("Own_prespecified_model_required")
        model_id = summary["model_id"]
        if entry["model_id"] not in {None, model_id}:
            raise ValueError("Queue_and_artifact_model_must_match")
        dataset_sha = summary.get("dataset_sha256")
        if not isinstance(dataset_sha, str) or SHA.fullmatch(dataset_sha) is None:
            raise ValueError("Frozen_dataset_SHA_required")
        if dataset_sha != recorded_config["probe"].get("dataset_sha256"):
            raise ValueError("Actual_summary_and_execution_dataset_SHA_must_match")
        state_sha_key = "final_dataset_sha256" if final else "dataset_sha256"
        if state.get(state_sha_key) not in {None, dataset_sha}:
            raise ValueError("Queue_and_artifact_dataset_must_match")
        dataset_path, cases, config, manifest, freeze = (
            final_inputs if final else (verify_uploaded_dataset(run, summary))
        )
        rows = (
            audit_final_science(values, hashes, cases, config, manifest, freeze)
            if final
            else (audit_science(values, hashes, cases, config, manifest))
        )
        counts = None if final else aggregate(rows)
        native, identities = values["native_proof.json"], values["identity_checks.json"]
        lens = values.get("controls/lens_quality.json", values.get("lens_quality.json"))
        policy = values["policy.json"]
        entry.update(
            model_id=model_id,
            dataset_sha256=dataset_sha,
            dataset_path=dataset_path,
            report_status="verified_FULL_FINAL_TEST" if final else "verified_FULL_development",
            scope="FINAL_TEST" if final else "DISC_VALID",
            FULL_verified=True,
            native_proof_verified=True,
            native_proof=native,
            identity_checks=identities,
            archive_sha256=receipt["archive_sha256"],
            artifact_sha256=hashes,
            run_dir=str(run.relative_to(root)),
            development_counts=counts,
            lens_quality=lens,
            candidates=values.get("candidates.json"),
            policy=policy,
            timings=values["timings.json"],
            scientific_status=summary.get("status"),
            final_test_opened=final,
            fresh_tensor_audit_performed=False,
        )
        if final:
            entry["final_counts"] = final_metrics(rows)
            entry["verified_global_freeze"] = freeze
        else:
            entry["lens_diagnostics"] = lens_diagnostics(values, config, run)
            entry["phenotype_diagnostics"] = phenotype_diagnostics(rows, values, policy)
            entry["timing_diagnostics"] = timing_diagnostics(rows, values)
        if entry["scheduler_status"] == "failed":
            entry["scheduler_transport_note_ko"] = (
                "회수 검사 호환 문제; 계산 완료 후 전체 파일 재검증 통과. "
                "일정 관리 상태 원문은 보존했습니다."
            )
        # A final report requires a separate explicit artifact and global barrier;
        # absence is never represented as zero repairs or zero harm.
        entry["final_test_barrier_passed"] = final_barrier_passed(state)
        if not entry["native_proof_verified"]:
            entry["report_status"] = "FULL_verified_native_proof_unavailable"
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        entry.update(
            report_status="verification_failed_or_incomplete",
            error_class=type(exc).__name__,
            FULL_verified=False,
            native_proof_verified=False,
        )
        message = str(exc)
        entry["error_code"] = (
            message
            if re.fullmatch(r"[A-Za-z0-9_]{1,160}", message)
            else ("validation_failure_details_not_public")
        )
    return entry


def fraction(correct, total):
    return f"{correct}/{total}개" if total is not None else "아직 결과 없음"


def baseline_overview(entries):
    """Combine disjoint development/test baseline counts, never intervention arms."""
    overview = []
    for model_id in MODELS:
        verified = [e for e in entries if e.get("FULL_verified") and e.get("model_id") == model_id]
        development = [e for e in verified if e.get("scope") == "DISC_VALID"]
        final = [e for e in verified if e.get("scope") == "FINAL_TEST"]
        if len(development) != 1 or len(final) != 1:
            continue
        groups = development[0]["development_counts"]
        baseline = [r for r in final[0]["final_counts"] if r["arm"] == "baseline"]
        if sum(r["available"] for r in groups) != 66 or len(baseline) != 1:
            continue
        if baseline[0]["available"] != 34:
            continue
        discovery_correct = sum(r["correct"] for r in groups)
        test_correct = baseline[0]["correct"]
        overview.append(
            {
                "model_id": model_id,
                "development_correct": discovery_correct,
                "development_cases": 66,
                "final_correct": test_correct,
                "final_cases": 34,
                "total_correct": discovery_correct + test_correct,
                "total_cases": 100,
                "scope": "baseline_only_not_steering_effect",
            }
        )
    return overview


def five_lines(entries):
    verified = [e for e in entries if e["FULL_verified"] and e.get("scope") != "FINAL_TEST"]
    final = [e for e in entries if e["FULL_verified"] and e.get("scope") == "FINAL_TEST"]
    baseline = []
    lure = other = 0
    for entry in verified:
        groups = entry["development_counts"]
        correct = sum(g["correct"] for g in groups)
        available = sum(g["available"] for g in groups)
        baseline.append(f"{entry['model_id'].split('Qwen3.5-')[-1]} {fraction(correct, available)}")
        lure += sum(g["designated_lure"] for g in groups)
        other += sum(g["OTHER"] for g in groups)
    lines = [
        f"파일 전체 검증을 통과한 실행: {len(verified) + len(final)}/{len(entries)}개. "
        "미완료 실행은 성능 0으로 세지 않았습니다.",
        "발견·검증용 정답 수: "
        + ("; ".join(baseline) if baseline else "아직 검증된 결과가 없습니다."),
        f"검증된 개발 데이터에서 예상 함정답 {lure}개, 다른 오답 {other}개. 두 오류를 구분합니다."
        if verified
        else "예상 함정답과 다른 오답은 결과 회수 후 따로 집계합니다.",
        "J-Lens 품질 대조쌍은 실행 결과 회수 후 집계합니다. 미측정을 낮은 성능으로 세지 않습니다.",
        "새 문제군 최종 검증은 모든 모델의 개입 규칙 고정 후에만 열립니다. "
        "현재 리포트는 개발 단계입니다.",
    ]
    coverage = [e.get("lens_diagnostics", {}) for e in verified]
    insufficient = [
        d for d in coverage if d.get("gate_status") == "insufficient_independent_control_coverage"
    ]
    unavailable = [
        e
        for e in verified
        if e.get("lens_diagnostics", {}).get("gate_status")
        == "unmeasured_published_classic_lens_unavailable"
    ]
    if insufficient:
        counts = {tuple(d["usable_pair_count_range"]) for d in insufficient}
        usable = (
            str(next(iter(counts))[0])
            if len(counts) == 1 and next(iter(counts))[0] == next(iter(counts))[1]
            else "일부"
        )
        lines[3] = (
            f"J-Lens 대조쌍 12개 중 {usable}개만 읽기 가능해 사전 기준 8개에 미달했습니다. "
            "렌즈가 나쁘다는 결과는 아닙니다."
        )
        if unavailable:
            lines[3] += (
                " "
                + "·".join(e["model_id"].split("Qwen3.5-")[-1] for e in unavailable)
                + "는 공개 기본 렌즈가 없어 미측정입니다."
            )
    elif unavailable:
        lines[3] = (
            "공개 기본 J-Lens가 없는 모델은 미측정으로 구분했습니다. "
            "읽기 점수만으로 함정의 원인을 증명하지 않습니다."
        )
    if verified and all(e["policy"].get("chosen") is None for e in verified):
        qualified = "; ".join(
            f"{e['model_id'].split('Qwen3.5-')[-1]} "
            f"{e['phenotype_diagnostics']['DISC_finished_correct_ON_pairs']}쌍"
            for e in verified
        )
        lines[4] = (
            f"함정 오답·대조 정답·추론 정답을 모두 확인한 발견쌍: {qualified}. "
            "공유 특징은 아직 찾지 못했습니다. 탐색 조건 부족이지, 가설이 틀렸다는 결론은 아닙니다."
        )
    if final:
        results = []
        for entry in final:
            arms = {r["arm"]: r for r in entry["final_counts"]}
            base, policy = arms["baseline"], arms.get("frozen_policy")
            suffix = entry["model_id"].split("Qwen3.5-")[-1]
            if policy:
                results.append(
                    f"{suffix} {base['correct']}/34→{policy['correct']}/34, "
                    f"교정 {policy['repairs']}개·손상 {policy['harms']}개"
                )
            else:
                results.append(f"{suffix} {base['correct']}/34, 안전 후보 없어 identity만 확인")
        lines[1] = "새 문제군 최종 결과: " + "; ".join(results)
        lines[4] = (
            "모든 모델 규칙을 고정한 뒤 같은 새 문제 34개로 검증했습니다. "
            "새 문제군 두 개의 파일럿이므로 넓은 일반화는 아직 확정하지 않습니다."
        )
        if all(e["policy"].get("chosen") is None for e in final):
            lines[4] = (
                "안전한 공유 특징 후보가 없어 새 문제군은 "
                "기본 출력과 그대로 두는 대조만 검사했습니다. "
                "특징 스티어링·무작위 방향은 미실행이며, "
                "성능 향상이나 가설 반박을 주장하지 않습니다."
            )
    return lines


def report(state_path=None, *, root=ROOT):
    state_path = (
        Path(state_path)
        if state_path
        else root / "results/analysis/jlens_generalization_20261010/state.json"
    )
    state = read_json(state_path) if state_path.exists() else {}
    jobs = state.get("jobs", {})
    if not isinstance(jobs, dict):
        raise ValueError("Typed_scheduler_jobs_required")
    entries = [
        audit_job(jid, job, state, root=root) for jid, job in jobs.items() if isinstance(job, dict)
    ]
    present_models = {e["model_id"] for e in entries}
    for model in MODELS:
        if model not in present_models:
            entries.append(
                {
                    "job_id": None,
                    "model_id": model,
                    "scheduler_status": "not_scheduled_or_unknown",
                    "report_status": "pending_or_unavailable",
                    "FULL_verified": False,
                    "native_proof_verified": False,
                    "development_counts": None,
                }
            )
    verified = [e for e in entries if e["FULL_verified"] and e.get("scope") != "FINAL_TEST"]
    finals = [e for e in entries if e["FULL_verified"] and e.get("scope") == "FINAL_TEST"]
    dataset_hashes = {e["dataset_sha256"] for e in verified}
    same_dataset = len(dataset_hashes) == 1 if verified else None
    if len(dataset_hashes) > 1:
        for entry in verified:
            entry["cross_model_comparable"] = False
    counts = [
        dict(model_id=e["model_id"], **row) for e in verified for row in e["development_counts"]
    ]
    final_counts = [
        dict(model_id=e["model_id"], **row) for e in finals for row in e["final_counts"]
    ]
    final_hashes = {e["dataset_sha256"] for e in finals}
    complete_final = len(finals) == 4 and len(final_hashes) == 1
    result = {
        "schema_version": 1,
        "date": "2026-10-10",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "verified_FINAL_TEST_complete"
        if complete_final
        else "verified_development_complete"
        if len(verified) == 4 and same_dataset
        else "partial_or_pending",
        "scope": "verified_FINAL_TEST_and_development" if finals else "DISC_VALID_only",
        "same_frozen_dataset": same_dataset,
        "global_freeze_barrier_passed": final_barrier_passed(state),
        "FINAL_TEST_read_by_reporter": bool(finals),
        "fresh_tensor_audit_performed": False,
        "runs": entries,
        "development_counts": counts,
        "lens_diagnostics": [
            dict(model_id=e["model_id"], **e["lens_diagnostics"]) for e in verified
        ],
        "phenotype_diagnostics": [
            dict(model_id=e["model_id"], **e["phenotype_diagnostics"]) for e in verified
        ],
        "runtime_diagnostics": [
            dict(model_id=e["model_id"], **e["timing_diagnostics"]) for e in verified
        ],
        "final_counts": final_counts,
        "final_same_frozen_dataset": len(final_hashes) == 1 if finals else None,
        "repair_and_harm": final_counts if finals else None,
        "repair_and_harm_status": "verified_FINAL_TEST_actual_ledger"
        if finals
        else ("requires_separate_verified_intervention_ledger"),
        "goal_status": "shared_trap_feature_and_generalized_steering_not_proven",
        "workflow_review": [
            {
                "proposal": "동일 문항의 추론 없는 기본 출력",
                "actual_ko": f"개발 66문항 전체 검증 {len(verified)}/4모델; "
                f"최종 34문항 전체 검증 {len(finals)}/4모델.",
            },
            {
                "proposal": "모든 층의 공개 기본 J-Lens",
                "actual_ko": "; ".join(
                    e["model_id"].split("Qwen3.5-")[-1]
                    + (
                        " 미측정: 공개 기본 렌즈 없음"
                        if e["lens_diagnostics"]["gate_status"]
                        == "unmeasured_published_classic_lens_unavailable"
                        else f" 0부터 센 {e['lens_diagnostics']['layers'][0]['layer']}–"
                        f"{e['lens_diagnostics']['layers'][-1]['layer']}층"
                    )
                    for e in verified
                )
                or "아직 전체 파일 검증 전",
            },
            {
                "proposal": "답이 아닌 중간 개념의 독립 품질 검사",
                "actual_ko": "계획 12쌍, 사전 최소 8쌍. "
                "사용 가능한 독립 쌍 수가 부족한 모델은 품질 부정 결과가 아니라 판정 불가.",
            },
            {
                "proposal": "적격 함정쌍으로 인과 개입·SAE 공유 특징 탐색",
                "actual_ko": "; ".join(
                    f"{e['model_id'].split('Qwen3.5-')[-1]} "
                    f"{len(e['phenotype_diagnostics']['DISC_qualified_families'])}문제군"
                    for e in verified
                )
                + ". 사전 최소 2문제군에 미달하면 탐색 미실행이며, 효과 0 측정이 아님.",
            },
            {
                "proposal": "새 문제군에서 스티어링·무작위 방향 대조",
                "actual_ko": "최종 실행은 안전 후보가 있을 때만 특징 스티어링·무작위 대조를 시행. "
                "후보가 없으면 기본 출력과 그대로 두는 identity 대조만 시행.",
            },
            {
                "proposal": "입력별 국소 자코비안·2–4차원 공통 공간",
                "actual_ko": "이번 파일럿에서는 미실행. 공유 특징 일반화 목표는 미달성; "
                "다음 단계는 trap·clean·추론 ON 행동 조건을 충족하는 데이터의 별도 보강.",
            },
        ],
        "official_references": [
            {
                "title": "Anthropic: Verbalizable Representations "
                "Form a Global Workspace in Language Models",
                "url": "https://transformer-circuits.pub/2026/workspace/index.html",
            },
            {
                "title": "Anthropic 공식 J-Lens 구현",
                "url": "https://github.com/anthropics/jacobian-lens",
            },
            {
                "title": "공개 렌즈 파일 저장소 — 실험 고정 revision "
                "9fa267f841d62aa468dab5b9b38c3dc45a82d863",
                "url": "https://huggingface.co/neuronpedia/jacobian-lens/tree/9fa267f841d62aa468dab5b9b38c3dc45a82d863",
            },
        ],
        "five_line_summary": five_lines(entries),
        "baseline_100_summary": baseline_overview(entries),
        "limits": [
            "동일 문항을 네 모델에서 평가한 횟수는 독립 문항 수가 아닙니다.",
            "파일 검증은 모델 내부 상태의 의미나 인과성을 증명하지 않습니다.",
            "J-Lens가 없는 층은 기본 읽기와 구분하며, 읽기 실패를 영향력 0으로 보지 않습니다.",
            "잘림·형식 실패는 실제 실패로 세되, 미실행은 별도로 표시합니다.",
            "clean은 문장 순서 대조이며 쉬운 문항으로 행동 검증되지 않았습니다. "
            "clean 오답만으로 근본적 풀이 불가능을 단정하지 않습니다.",
            "추론 ON 출력이 예산 내 끝나지 않으면 정답 여부 미확인입니다. "
            "생각 부분의 정답은 완성된 답으로 세지 않습니다.",
            "J-Lens 대조쌍이 최소 8개에 못 미치면 품질 검증 부족입니다. "
            "여러 층과 토큰 위치를 독립 문항 수로 더하지 않습니다.",
            "측정된 GPU 작업 내부 시간은 부팅·설치·대기·파일 회수 시간을 제외하므로 "
            "총 소요 시간과 다릅니다.",
            "무작위 대조는 후보 자체의 BF16 편집 크기에 맞춥니다. 미실행 대조는 0 효과가 아닙니다.",
        ],
    }
    return result


def render_html(result):
    def esc(text):
        return html.escape(str(text))

    lines = "".join(f"<li>{esc(line)}</li>" for line in result["five_line_summary"])
    overview_rows = "".join(
        f"<tr><td>{esc(r['model_id'])}</td><td>{r['development_correct']}/66</td>"
        f"<td>{r['final_correct']}/34</td><td>{r['total_correct']}/100</td></tr>"
        for r in result.get("baseline_100_summary", [])
    )
    overview_section = (
        "<h2>같은 합성 100문항 — 개입 없는 정답 수</h2>"
        "<p>개발 66개와 새 문제군 34개의 기본 출력만 합쳤습니다. "
        "특징 스티어링 성과나 외부 검증 벤치마크 점수가 아닙니다.</p>"
        "<table><tr><th>모델</th><th>개발 66문항</th><th>새 34문항</th>"
        f"<th>전체 100문항</th></tr>{overview_rows}</table>"
        if overview_rows
        else ""
    )
    runs = "".join(
        f"<tr><td>{esc(e['model_id'])}</td><td>{esc(e['scheduler_status'])}"
        f"<br>{esc(e.get('scheduler_transport_note_ko', ''))}</td>"
        f"<td>{esc(e['report_status'])}</td>"
        f"<td>{'통과' if e['FULL_verified'] else '미확인'}</td></tr>"
        for e in result["runs"]
    )
    counts = (
        "".join(
            f"<tr><td>{esc(r['model_id'])}</td><td>{esc(r['split'])}</td><td>{esc(r['condition'])}</td>"
            f"<td>{r['correct']}/{r['available']}</td><td>{r['designated_lure']}</td>"
            f"<td>{r['OTHER']}</td><td>{r['invalid']}</td><td>{r['truncated']}</td><td>{r['unavailable']}</td></tr>"
            for r in result["development_counts"]
        )
        or '<tr><td colspan="9">아직 파일 검증을 통과한 결과가 없습니다.</td></tr>'
    )
    lens_cards = []
    coverage_rows, pair_rows, solvability_rows, family_rows, runtime_rows = [], [], [], [], []
    for run in result["runs"]:
        if not run["FULL_verified"] or run.get("scope") == "FINAL_TEST":
            continue
        lens_json = esc(json.dumps(run["lens_quality"], ensure_ascii=False, indent=2))
        policy_json = esc(
            json.dumps(
                {"candidates": run["candidates"], "policy": run["policy"]},
                ensure_ascii=False,
                indent=2,
            )
        )
        lens_cards.append(
            f"<h3>{esc(run['model_id'])}</h3><details><summary>읽기 품질·렌즈 출처</summary>"
            f"<pre>{lens_json}</pre></details>"
            f"<details><summary>후보와 고정 규칙</summary><pre>"
            f"{policy_json}"
            "</pre></details>"
        )
        diagnostic = run["lens_diagnostics"]
        pair_range = diagnostic["usable_pair_count_range"]
        usable = (
            "미측정"
            if pair_range is None
            else str(pair_range[0])
            if pair_range[0] == pair_range[1]
            else f"{pair_range[0]}–{pair_range[1]}"
        )
        coverage_rows.append(
            f"<tr><td>{esc(run['model_id'])}</td><td>{diagnostic['planned_independent_pairs']}</td>"
            f"<td>{esc(usable)}</td><td>{diagnostic['min_complete_pairs_prespecified']}</td>"
            f"<td>{esc(diagnostic['interpretation_ko'])}</td></tr>"
        )
        for example in diagnostic["posthoc_diagnostic_examples"]:
            lens_cards.append(f"<p class='note'>{esc(example['interpretation_ko'])}</p>")
        phenotype = run["phenotype_diagnostics"]
        for row in phenotype["paired_OFF_counts"]:
            pair_rows.append(
                f"<tr><td>{esc(run['model_id'])}</td><td>{esc(row['split'])}</td>"
                f"<td>{row['scenario_pairs']}</td><td>{row['trap_wrong_clean_correct']}</td>"
                f"<td>{row['trap_correct_clean_wrong']}</td><td>{row['both_correct']}</td>"
                f"<td>{row['both_wrong']}</td></tr>"
            )
        solvability_rows.append(
            f"<tr><td>{esc(run['model_id'])}</td><td>{phenotype['DISC_trap_wrong_clean_correct_before_ON']}</td>"
            f"<td>{phenotype['DISC_finished_correct_ON_pairs']}</td>"
            f"<td>{phenotype['DISC_ON_incomplete_or_unconfirmed_pairs']}</td>"
            f"<td>{len(phenotype['DISC_qualified_families'])}/2</td>"
            f"<td>{esc(phenotype['causal_and_SAE_screen_interpretation_ko'])}</td></tr>"
        )
        for row in phenotype["family_condition_counts"]:
            family_rows.append(
                f"<tr><td>{esc(run['model_id'])}</td><td>{esc(row['split'])}</td>"
                f"<td>{esc(row['semantic_lineage'])}</td><td>{esc(row['condition'])}</td>"
                f"<td>{row['correct']}/{row['available']}</td></tr>"
            )
        timing = run["timing_diagnostics"]

        def seconds(value):
            return "미측정" if value is None else f"{value:.2f}초"

        lens_read_time = (
            "미측정"
            if diagnostic["gate_status"] == "unmeasured_published_classic_lens_unavailable"
            else seconds(
                timing["lens_positive_readout_seconds"]
                + timing["lens_development_answer_map_seconds"]
            )
        )
        runtime_rows.append(
            f"<tr><td>{esc(run['model_id'])}</td>"
            f"<td>{seconds(timing['model_download_load_and_verification_seconds'])}</td>"
            f"<td>{seconds(timing['OFF_total_generation_seconds'])}/{timing['OFF_case_count']}개</td>"
            f"<td>{seconds(timing['OFF_median_generation_seconds'])}</td>"
            f"<td>{seconds(timing['ON_generation_seconds'])}/{timing['ON_actual_generation_calls']}회</td>"
            f"<td>{esc(lens_read_time)}</td><td>{seconds(timing['measured_native_job_seconds'])}</td></tr>"
        )
    limits = "".join(f"<li>{esc(value)}</li>" for value in result["limits"])
    final_rows = "".join(
        f"<tr><td>{esc(r['model_id'])}</td><td>{esc(r['arm'])}</td>"
        f"<td>{r['correct']}/{r['available']}</td>"
        f"<td>{r['repairs']}/{r['repair_opportunities']}</td>"
        f"<td>{r['harms']}/{r['harm_opportunities']}</td><td>{r['unavailable']}</td></tr>"
        for r in result.get("final_counts", [])
    )
    final_section = (
        (
            "<table><tr><th>모델</th><th>개입</th><th>정답</th><th>교정/기회</th>"
            "<th>손상/기회</th><th>미실행</th></tr>" + final_rows + "</table>"
        )
        if final_rows
        else "<p>독립 최종 검증은 미측정입니다. 교정·손상 0개라는 뜻이 아닙니다.</p>"
    )
    workflow_rows = "".join(
        f"<tr><td>{esc(r['proposal'])}</td><td>{esc(r['actual_ko'])}</td></tr>"
        for r in result["workflow_review"]
    )
    references = "".join(
        f"<li><a href='{esc(r['url'])}'>{esc(r['title'])}</a></li>"
        for r in result["official_references"]
    )
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>J-Lens 일반화 실험 · 2026-10-10</title><style>
body{{font:16px/1.7 system-ui,sans-serif;max-width:1100px;
margin:36px auto;padding:0 20px;color:#1e293b}}
h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #dce3ec;padding:10px;text-align:left}}th{{background:#f1f5f9}}
.note{{background:#f8fafc;border-left:4px solid #4f46e5;padding:16px}}
pre{{white-space:pre-wrap;word-break:break-word;font-size:12px}}
</style><h1>일반화 가능한 함정 특징 찾기</h1>
<p>2026-10-10 · 상태: {esc(result["status"])} · 파일 검증을 통과한 결과만 공개</p>
<div class="note"><ol>{lines}</ol></div>{overview_section}<h2>실행 상태</h2>
<table><tr><th>모델</th><th>일정 관리 상태(원문)</th><th>보고 상태</th>
<th>전체 파일 검증</th></tr>{runs}</table>
<h2>제안 → 실제 실행</h2>
<p>공통 함정 특징을 찾아 새 문제를 교정하는 최종 목표는 아직 달성하지 못했습니다.</p>
<table><tr><th>계획</th><th>실행·한계</th></tr>{workflow_rows}</table>
<h2>정답·오답 구분</h2><p>정답 수/회수된 실행 수. 함정답과 다른 오답을 분리했습니다.</p>
<table><tr><th>모델</th><th>분할</th><th>문항</th><th>정답</th><th>함정답</th><th>다른 오답</th>
<th>형식 실패</th><th>잘림</th><th>미실행</th></tr>{counts}</table>
<h2>trap·clean 행동 조건</h2>
<p>clean은 사실을 유지한 문장 순서 대조입니다.
쉬운 문제로 검증된 것이 아니므로 clean 오답만으로 풀이 불가능을 단정할 수 없습니다.</p>
<p>DISC 15쌍은 3개 문제군 × 5개 조건값의 시나리오 쌍입니다. 15개 독립 문제군이 아닙니다.</p>
<table><tr><th>모델</th><th>분할</th><th>시나리오 쌍</th><th>trap 오답·clean 정답</th>
<th>trap 정답·clean 오답</th><th>둘 다 정답</th><th>둘 다 오답</th></tr>{"".join(pair_rows)}</table>
<h3>추론 ON 확인과 특징 탐색 조건</h3><p>출력이 예산 내 끝나지 않으면 미확인입니다.
생각 부분에 정답이 보이더라도 완성된 답으로 세지 않았습니다.</p>
<table><tr><th>모델</th><th>ON 확인 대상 쌍</th><th>ON 완성 정답 쌍</th><th>미완료·미확인 쌍</th>
<th>적격 문제군/최소 기준</th><th>인과·SAE 탐색</th></tr>{"".join(solvability_rows)}</table>
<details><summary>문제군·조건별 정답 수</summary><table><tr><th>모델</th><th>분할</th>
<th>문제군</th><th>조건</th><th>정답</th></tr>{"".join(family_rows)}</table></details>
<h2>새 문제군 검증: 교정·손상·무작위 대조</h2>{final_section}
<h2>J-Lens 품질: 문항 부족과 낮은 성능 구분</h2>
<p>독립 대조쌍은 서로 다른 두 개념을 양방향으로 확인하는 한 쌍입니다.
여러 층·두 토큰 위치를 문항 수에 더하지 않았습니다.</p>
<table><tr><th>모델</th><th>계획 쌍</th><th>사용 가능 쌍/층</th><th>사전 최소 쌍</th><th>해석</th>
</tr>{"".join(coverage_rows)}</table>
{"".join(lens_cards) or "<p>아직 검증된 읽기 결과가 없습니다.</p>"}
<h2>측정 시간 — 부팅·설치·대기·파일 회수 제외</h2>
<p>아래 총시간은 모델 작업 내부에서 잰 시간입니다.
처음 실행 요청부터 완료까지 걸린 총시간이 아닙니다.
OFF 생성보다 모델 다운로드·적재·검증과 긴 ON 출력이 주요 병목입니다.</p>
<table><tr><th>모델</th><th>모델 적재·검증</th><th>OFF 생성 합/문항</th><th>OFF 문항당 중앙값</th>
<th>ON 생성 합/출력</th><th>J-Lens 읽기·지도 계산</th><th>작업 내부 총시간</th>
</tr>{"".join(runtime_rows)}</table>
<h2>해석 범위</h2><ul>{limits}</ul><h2>공식 참고자료</h2><ul>{references}</ul></html>"""


def csv_content(rows):
    fields = [
        "model_id",
        "split",
        "condition",
        "planned",
        "available",
        "correct",
        "accuracy",
        "designated_lure",
        "OTHER",
        "invalid",
        "truncated",
        "unavailable",
        "median_seconds",
        "timing_rows",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def verified_examples_bundle(result):
    """Bind optional development examples to all four already-audited FULL files."""
    runs = {
        e["model_id"]: e
        for e in result["runs"]
        if e["FULL_verified"] and e.get("scope") == "DISC_VALID"
    }
    if set(runs) != set(MODELS):
        return None
    source = ROOT / "results/analysis/jlens_generalization_20261010_final_bridge"
    paths = [source / "examples.json", source / "examples.html"]
    if any(not p.is_file() or p.is_symlink() for p in paths):
        return None
    try:
        raw_json, raw_html = (p.read_bytes() for p in paths)
        examples = json.loads(raw_json)
        if examples["safety"]["FINAL_TEST_rows_read_by_this_report"] is not False:
            return None
        embedded = re.search(
            r'<script id="report-data" type="application/json">(.*?)</script>',
            raw_html.decode("utf-8"),
            re.DOTALL,
        )
        if embedded is None or json.loads(embedded.group(1)) != examples:
            return None
        summaries = examples["baseline_summary"]
        if len(summaries) != 4 or {e["model_id"] for e in summaries} != set(MODELS):
            return None
        baselines, on_attempts = {}, {}
        for summary in summaries:
            model = summary["model_id"]
            entry = runs[model]
            path = Path(entry["run_dir"]).as_posix() + "/artifacts/development.json"
            if summary["source_development_path"] != path:
                return None
            raw = (ROOT / path).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if (
                digest != entry["artifact_sha256"]["development.json"]
                or digest != summary["source_development_sha256"]
            ):
                return None
            rows = rows_from(json.loads(raw))
            if summary["total"] != len(rows) or summary["correct"] != sum(
                r["answer_label"] == "correct" for r in rows
            ):
                return None
            baselines[model] = {r["case_id"]: r for r in rows}
            on_path = ROOT / entry["run_dir"] / "artifacts/DISC_ON_solvability.json"
            on_raw = on_path.read_bytes()
            if (
                hashlib.sha256(on_raw).hexdigest()
                != entry["artifact_sha256"]["DISC_ON_solvability.json"]
            ):
                return None
            on_attempts[model] = json.loads(on_raw)
        for example in examples["examples"]:
            if example["split"] not in {"DISC", "VALID"}:
                return None
            observations = example["observations"]
            if len(observations) != 4 or {o["model_id"] for o in observations} != set(MODELS):
                return None
            for observed in observations:
                model = observed["model_id"]
                for condition in ("trap", "clean"):
                    row = observed[condition]
                    actual = baselines[model][row["case_id"]]
                    if (
                        actual["pair_id"] != example["pair_id"]
                        or actual["correct_answer"] != example["correct_answer"]
                        or actual["lure_answer"] != example["designated_foil"]
                        or actual["question"] != example["actual_question_en"][condition]
                        or any(
                            row[k] != actual[k] for k in ("raw_text", "answer", "behavior_label")
                        )
                    ):
                        return None
                for row in observed["reasoning_on"]:
                    matches = [
                        r
                        for r in on_attempts[model]
                        if r["case_id"] == row["case_id"]
                        and r["effective_generation_policy"]["max_new_tokens"]
                        == row["solvability_budget"]
                    ]
                    if len(matches) != 1 or any(
                        row[k] != matches[0][k]
                        for k in (
                            "answer",
                            "behavior_label",
                            "output_tokens",
                            "hit_max_tokens",
                            "valid_complete_answer",
                        )
                    ):
                        return None
        return raw_json, raw_html
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_report(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    html_report = render_html(result)
    (output / "summary.json").write_text(raw, encoding="utf-8")
    (output / "report.html").write_text(html_report, encoding="utf-8")
    (output / "development_counts.csv").write_text(
        csv_content(result["development_counts"]), encoding="utf-8-sig"
    )
    final_fields = [
        "model_id",
        "arm",
        "planned",
        "available",
        "unavailable",
        "correct",
        "accuracy",
        "repairs",
        "repair_opportunities",
        "harms",
        "harm_opportunities",
        "net_correct_gain",
        "family_macro_accuracy_delta",
        "family_count",
        "complete_same_case_comparison",
        "uncertainty",
    ]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=final_fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(result.get("final_counts", []))
    (output / "final_counts.csv").write_text(buffer.getvalue(), encoding="utf-8-sig")
    overview = result.get("baseline_100_summary", [])
    overview_csv = io.StringIO(newline="")
    overview_writer = csv.DictWriter(
        overview_csv,
        fieldnames=[
            "model_id",
            "development_correct",
            "development_cases",
            "final_correct",
            "final_cases",
            "total_correct",
            "total_cases",
            "scope",
        ],
    )
    overview_writer.writeheader()
    overview_writer.writerows(overview)
    (output / "baseline_100_summary.csv").write_text(overview_csv.getvalue(), encoding="utf-8-sig")
    # Presentation copies are allowed only when at least one collected run was
    # genuinely checked. Pending queue metadata must not appear as a result.
    if any(e["FULL_verified"] for e in result["runs"]):
        PRESENTATION.mkdir(parents=True, exist_ok=True)
        verified_final = any(
            e["FULL_verified"] and e.get("scope") == "FINAL_TEST" for e in result["runs"]
        )
        stem = (
            "jlens_generalization_final" if verified_final else "jlens_generalization_development"
        )
        (PRESENTATION / (stem + ".json")).write_text(raw, encoding="utf-8")
        (PRESENTATION / (stem + ".html")).write_text(html_report, encoding="utf-8")
        if verified_final:
            (PRESENTATION / "final_counts.csv").write_text(buffer.getvalue(), encoding="utf-8-sig")
            (PRESENTATION / "baseline_100_summary.csv").write_text(
                overview_csv.getvalue(), encoding="utf-8-sig"
            )
            examples = verified_examples_bundle(result)
            if examples is not None:
                raw_examples, html_examples = examples
                (PRESENTATION / "jlens_generalization_examples.json").write_bytes(raw_examples)
                (PRESENTATION / "jlens_generalization_examples.html").write_bytes(
                    html_examples.replace(
                        b'href="examples.json"', b'href="jlens_generalization_examples.json"'
                    )
                )
                linked_report = html_report.replace(
                    "</html>",
                    '<p><a href="jlens_generalization_examples.html">'
                    "실제 문항·모델 출력 사례집 — 개발 데이터만 사용</a></p></html>",
                )
                (PRESENTATION / (stem + ".html")).write_text(linked_report, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--audit-run", help="Verify one collected development run; no writes.")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_run:
        checked = audit_job(
            "explicit_single_run_audit",
            {"run_dir": args.audit_run, "status": "explicit_audit"},
            {},
        )
        success = checked["FULL_verified"] and checked["native_proof_verified"]
        print(
            json.dumps(
                {
                    "status": (
                        "verified_FINAL_TEST"
                        if checked.get("scope") == "FINAL_TEST"
                        else "verified_development_FINAL_TEST_sealed"
                    )
                    if success
                    else "audit_failed",
                    "model_id": checked.get("model_id"),
                    "error_class": checked.get("error_class"),
                    "error_code": checked.get("error_code"),
                    "FULL_verified": checked["FULL_verified"],
                    "native_proof_verified": checked["native_proof_verified"],
                    "development_counts": checked.get("development_counts"),
                    "final_counts": checked.get("final_counts"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if success else 1
    result = report(args.state)
    if args.save:
        save_report(result, args.output_root)
    print(
        json.dumps(
            {
                "status": result["status"],
                "five_line_summary": result["five_line_summary"],
                "saved": args.save,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

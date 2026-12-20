"""Fail-closed follow-up reports; no GPU calls and no pooling old cohorts.

--audit-run verifies one complete collected job. Only --save writes reports.
Raw scheduler failure, incomplete files, unmeasured controls and zero effects
are distinct. Imported helpers never execute the previous experiment.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import tomllib
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import report_jlens_generalization_20261010 as previous  # noqa: E402

OUTPUT = ROOT / "results/analysis/jlens_followup_20261010"
PRESENTATION = ROOT / "results/analysis/presentation/2026-10-10/followup"
JOB = "jlens_followup_20261010"
FROZEN_WORKER_SHA256 = "f9ff6b1cf8c829a2a69411bf27931edaeb211490bba0d35dc045b2a0d26f70ef"
PHASES = {"clean_screen", "causal_screen", "feature_scan", "direction_transfer", "lens_calibration"}
RUN_NAME = re.compile(
    r"research_20261010_jfollow_r([0-9]{2})_"
    r"(clean_screen|causal_screen|feature_scan|direction_transfer|lens_calibration)_"
    r"(2b|9b|27b|35ba3b)\Z"
)
SIZE_MODEL = dict(zip(("2b", "9b", "27b", "35ba3b"), previous.MODELS, strict=True))
REQUIRED = {
    "summary.json",
    "progress.json",
    "timings.json",
    "native_proof.json",
    "identity_checks.json",
    "config_snapshot.json",
    "model_manifest.json",
    "job.log",
    "followup.json",
    "behavior.json",
    "reasoning.json",
    "interventions.json",
    "candidates.json",
    "captured_states.pt",
    "case_metadata.json",
    "stage_complete.json",
    "capture_instrumentation.json",
    "positive_control_behavior.json",
}


def fail(code):
    raise ValueError(code)


def exact(value, expected, code):
    if type(value) is not type(expected) or value != expected:
        fail(code)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def finite(value):
    return type(value) in {float, int} and math.isfinite(value)


def canonical_json_value(value):
    """Keep scalar types exact while allowing whitespace/object-key reordering."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def verify_frozen_parent_content(original_bytes, uploaded_value, audited_original_sha):
    """Bind both independently hashed copies, allowing JSON formatting only."""
    if sha_bytes(original_bytes) != audited_original_sha or canonical_json_value(
        json.loads(original_bytes)
    ) != canonical_json_value(uploaded_value):
        fail("Uploaded_frozen_parent_must_preserve_exact_FULL_JSON_values_and_types")


def verify_full(run):
    """Verify every collected byte before interpreting any scientific rows."""
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
    name = config["run"]["name"]
    match = RUN_NAME.fullmatch(name)
    if config["run"].get("job") != JOB or match is None:
        fail("Exact_owned_followup_namespace_required")
    round_number, phase, size = match.groups()
    if config["model"]["id"] != SIZE_MODEL[size] or config["probe"].get("phase") != phase:
        fail("Exact_run_model_and_phase_required")
    receipt = previous.read_json(run / "collection_receipt.json")
    collection = previous.read_json(run / "collection_status.json")
    execution = previous.read_json(run / "exec_status.json")
    archive = run / "artifacts.zip"
    digest = receipt.get("archive_sha256")
    if (
        collection.get("status") != "collected"
        or collection.get("compute_status") != "validated_complete"
        or receipt.get("scope") != "full"
        or type(execution.get("returncode")) is not int
        or execution["returncode"] != 0
        or execution.get("done_marker_seen") is not True
        or execution.get("failure_codes") != []
        or not isinstance(digest, str)
        or previous.SHA.fullmatch(digest) is None
        or previous.sha_file(archive) != digest
        or execution.get("archive_sha256") != digest
        or type(receipt.get("archive_bytes")) is not int
        or receipt["archive_bytes"] != archive.stat().st_size
        or receipt.get("not_collected_from_full_manifest", []) != []
    ):
        fail("Complete_FULL_success_and_real_DONE_required")
    manifest = previous.read_json(run / "artifacts/artifact_manifest.json")
    remote = "/content/mindscopex_artifacts/" + name
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != JOB
        or manifest.get("remote_run_dir") != remote
        or collection.get("remote_run_dir") != remote
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
    ):
        fail("Successful_exact_remote_followup_manifest_required")
    expected = {}
    for item in manifest.get("files", []):
        member = item.get("name")
        if (
            not previous.safe_member(member)
            or member == "artifact_manifest.json"
            or member in expected
            or type(item.get("size")) is not int
            or item["size"] < 0
            or not isinstance(item.get("sha256"), str)
            or previous.SHA.fullmatch(item["sha256"]) is None
        ):
            fail("Unique_safe_FULL_manifest_inventory_required")
        expected[member] = item
    values, hashes = {}, {}
    with zipfile.ZipFile(archive) as bundled:
        names = bundled.namelist()
        if (
            len(set(names)) != len(names)
            or any(not previous.safe_member(n) for n in names)
            or set(names) != set(expected) | {"artifact_manifest.json"}
            or not REQUIRED.issubset(names)
            or bundled.testzip() is not None
        ):
            fail("Complete_exact_FULL_archive_and_CRC_required")
        for member in names:
            local = run / "artifacts" / member
            if any(p.is_symlink() for p in (local, *local.parents)):
                fail("Regular_collected_artifacts_required")
            raw = local.read_bytes()
            if bundled.read(member) != raw:
                fail("Collected_local_bytes_must_match_FULL_archive")
            member_sha = sha_bytes(raw)
            hashes[member] = member_sha
            if member != "artifact_manifest.json" and (
                expected[member]["sha256"] != member_sha or expected[member]["size"] != len(raw)
            ):
                fail("Every_FULL_member_SHA_and_length_required")
            if member.endswith(".json"):
                proof = receipt.get("json_files", {}).get(member, {})
                if proof.get("sha256") != member_sha or proof.get("size") != len(raw):
                    fail("Every_JSON_member_collection_receipt_required")
                values[member] = json.loads(raw)
    return config, phase, int(round_number), values, hashes, receipt


def verify_source(run, config, values):
    receipt = previous.read_json(run / "source_upload_receipt.json")
    source = run / "source.zip"
    if (
        receipt.get("status") != "verified_complete_source_upload"
        or receipt.get("source_sha256") != previous.sha_file(source)
        or receipt.get("source_size_bytes") != source.stat().st_size
    ):
        fail("Verified_complete_source_upload_required")
    probe, provenance = config["probe"], config.get("provenance", {})
    dataset_path, dataset_sha = probe["dataset_path"], probe["dataset_sha256"]
    model_path = probe["model_manifest_path"]
    config_path = "experiments/configs/" + config["run"]["name"] + ".toml"
    job_path = "experiments/jobs/" + JOB + ".py"
    if any(not previous.safe_member(p) for p in (dataset_path, model_path, config_path, job_path)):
        fail("Safe_exact_uploaded_inputs_required")
    with zipfile.ZipFile(source) as archive:

        def unique(member):
            if archive.namelist().count(member) != 1:
                fail("Exactly_one_uploaded_source_member_required")
            return archive.read(member)

        dataset_raw = unique(dataset_path)
        if sha_bytes(dataset_raw) != dataset_sha:
            fail("Actual_uploaded_dataset_SHA_required")
        dataset = json.loads(dataset_raw)
        cases = previous.rows_from(dataset)
        if any(c.get("split") not in {"DISC", "VALID"} for c in cases):
            fail("Followup_development_DISC_VALID_only_never_TEST_required")
        for case in cases:
            expected_selection = case["split"] == "DISC" and case["condition"] != "ordinary"
            exact(
                case.get("feature_selection_allowed"),
                expected_selection,
                "Prespecified_feature_selection_scope_required",
            )
            exact(
                case.get("hyperparameter_selection_allowed"),
                expected_selection,
                "VALID_must_not_tune_prompts_doses_or_layers",
            )
            if "steering_direction_fit_allowed" in case:
                exact(
                    case["steering_direction_fit_allowed"],
                    expected_selection,
                    "VALID_must_not_fit_steering_directions",
                )
        prepared = []
        for case in cases:
            regions = dict(case.get("semantic_regions", {}))
            if "lure_cue" in regions and "salient_cue" not in regions:
                regions["salient_cue"] = regions["lure_cue"]
            prepared.append(
                dict(
                    case,
                    semantic_regions=regions,
                    prompt=case["question"] + " Give one number only.\nAnswer:",
                )
            )
        cases = prepared
        if len({c.get("case_id") for c in cases}) != len(cases) or not cases:
            fail("Unique_nonempty_frozen_case_inventory_required")
        if unique(config_path) != (run / "config.toml").read_bytes():
            fail("Exact_uploaded_execution_config_required")
        if sha_bytes(unique(job_path)) != provenance.get("job_source_sha256"):
            fail("Pinned_uploaded_followup_job_source_SHA_required")
        if provenance["job_source_sha256"] != FROZEN_WORKER_SHA256:
            fail("Explicitly_audited_frozen_followup_worker_required")
        for filename, key in (
            ("experiments/jobs/jlens_generalization_20261010.py", "development_job_source_sha256"),
            ("experiments/jobs/jlens_generalization_v2_20261010.py", "generation_adapter_sha256"),
            ("src/mindscopex_analysis/jlens_published_20261010.py", "jlens_helper_sha256"),
        ):
            if sha_bytes(unique(filename)) != provenance.get(key):
                fail("Pinned_uploaded_analysis_and_generation_dependencies_required")
        model_raw = unique(model_path)
        if sha_bytes(model_raw) != provenance.get("model_manifest_sha256"):
            fail("Pinned_uploaded_model_manifest_SHA_required")
        model = json.loads(model_raw)["models"][config["model"]["id"]]
        if (
            config["model"].get("revision") != model["revision"]
            or config["model"].get("dtype") != "bfloat16"
            or config["model"].get("attn_implementation") != "sdpa"
        ):
            fail("Pinned_revision_native_precision_and_attention_required")
        controls = []
        if config["probe"]["phase"] == "lens_calibration":
            controls_path = probe["controls_path"]
            if not previous.safe_member(controls_path):
                fail("Safe_uploaded_positive_controls_required")
            controls_raw = unique(controls_path)
            if sha_bytes(controls_raw) != probe["controls_sha256"]:
                fail("Pinned_uploaded_positive_controls_SHA_required")
            controls_asset = json.loads(controls_raw)
            for case in controls_asset.get("cases", controls_asset.get("controls", [])):
                controls.append(
                    dict(
                        case,
                        primary_type=case.get("primary_type", "premise"),
                        prompt=case["question"] + " Give one number only.\nAnswer:",
                        semantic_regions={"decisive_premise": case["probe_region"]},
                    )
                )
            if len(controls) != len({c["case_id"] for c in controls}) or not controls:
                fail("Unique_nonempty_positive_controls_required")
        parent = None
        if config["probe"]["phase"] != "clean_screen":
            parent_path, parent_sha = probe["parent_result_path"], probe["parent_result_sha256"]
            if not previous.safe_member(parent_path):
                fail("Safe_frozen_parent_path_required")
            parent_raw = unique(parent_path)
            if sha_bytes(parent_raw) != parent_sha:
                fail("Exact_uploaded_frozen_parent_JSON_SHA_required")
            parent = json.loads(parent_raw)
            if (
                parent.get("complete") is not True
                or parent.get("job") != JOB
                or parent.get("dataset_sha256") != dataset_sha
                or parent.get("model_id") != config["model"]["id"]
                or parent.get("model_manifest") != model
                or parent.get("FINAL_TEST_opened") is not False
            ):
                fail("Completed_same_cohort_frozen_parent_required")
    exact(values["config_snapshot.json"], config, "Actual_config_snapshot_must_match")
    exact(values["model_manifest.json"], model, "Actual_model_manifest_must_match")
    exact(values["case_metadata.json"], cases, "Actual_prepared_case_inventory_must_match")
    if values["summary.json"].get("dataset_sha256") != dataset_sha:
        fail("Scientific_summary_dataset_SHA_must_match")
    return cases, model, dataset, parent, controls


def verify_native(values, model, config):
    proof = values["native_proof.json"]
    wanted = {
        "model_id": config["model"]["id"],
        "requested_revision": model["revision"],
        "config_sha256": model["config_sha256"],
        "verified_snapshot_shards": model["shards"],
        "head_dtype": "torch.bfloat16",
        "model_eval": True,
        "parameters_frozen": True,
        "quantization_applied": False,
        "CPU_or_disk_offload": False,
        "whole_weight_continuity_checked": True,
        "whole_weight_continuity_passed": True,
        "weights_unchanged": True,
        "all_identity_checks_passed": True,
        "hooks_unchanged": True,
        "hooks_restored": True,
    }
    for key, expected in wanted.items():
        exact(proof.get(key), expected, "Pinned_native_BF16_model_continuity_required")
    if not proof.get("initial_weight_snapshot") or proof["initial_weight_snapshot"] != proof.get(
        "final_weight_snapshot"
    ):
        fail("Whole_model_weights_unchanged_required")
    identities = values["identity_checks.json"]
    checks = identities.get("checks")
    if not isinstance(checks, list) or identities.get("passed") is not True:
        fail("Actual_identity_check_records_required")
    if not checks or any(r.get("passed") is not True for r in checks):
        fail("Successful_nonempty_identity_checks_required")
    exact(proof.get("identity_check_count"), len(checks), "Actual_identity_count_must_match")


def counts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["split"],
                row["semantic_lineage"],
                row["condition"],
                row.get("clean_style", row["condition"]),
            )
        ].append(row)
    output = []
    for (split, family, condition, style), selected in sorted(groups.items()):
        labels = Counter(previous.answer_category(r) for r in selected)
        output.append(
            {
                "split": split,
                "mechanism_family": family,
                "condition": condition,
                "style": style,
                "cases": len(selected),
                "correct": labels["correct"],
                "designated_lure": labels["designated_lure"],
                "OTHER": labels["OTHER"],
                "invalid": labels["invalid"],
                "truncated": labels["truncated"],
                "unavailable": labels["unavailable"],
            }
        )
    return output


def paired_counts(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row["condition"] not in {"trap", "clean"}:
            continue
        style = row.get("clean_style", "original" if row["condition"] == "trap" else "clean")
        if style in pairs[row["pair_id"]]:
            fail("Unique_case_per_scenario_and_style_required")
        pairs[row["pair_id"]][style] = row
    groups = defaultdict(list)
    for pair, surfaces in pairs.items():
        if "original" not in surfaces:
            fail("Same_scenario_original_baseline_required")
        base = surfaces["original"]
        for style, row in surfaces.items():
            if style != "original":
                if row["correct_answer"] != base["correct_answer"]:
                    fail("Clean_styles_must_preserve_correct_answer")
                groups[(base["split"], base["semantic_lineage"], style)].append((pair, base, row))
    output = []
    for (split, family, style), selected in sorted(groups.items()):
        repairs = sum(
            b["answer_label"] != "correct" and a["answer_label"] == "correct"
            for _, b, a in selected
        )
        harms = sum(
            b["answer_label"] == "correct" and a["answer_label"] != "correct"
            for _, b, a in selected
        )
        output.append(
            {
                "split": split,
                "mechanism_family": family,
                "style": style,
                "scenario_pairs": len(selected),
                "original_correct": sum(b["answer_label"] == "correct" for _, b, _ in selected),
                "clean_correct": sum(a["answer_label"] == "correct" for _, _, a in selected),
                "rescues": repairs,
                "hurts": harms,
                "net_correct_gain": repairs - harms,
            }
        )
    return output


def verify_reasoning(rows, cases, model_id, inventory):
    lookup = {c["case_id"]: c for c in cases}
    measured, completed = set(), set()
    for row in rows:
        cid = row.get("case_id")
        policy = row.get("effective_generation_policy", {})
        budget = policy.get("max_new_tokens")
        key = (cid, budget)
        if key in measured or cid not in lookup or budget not in {1024, 2048}:
            fail("Unique_bounded_native_ON_rows_required")
        if lookup[cid]["split"] != "DISC" or lookup[cid]["condition"] != "trap":
            fail("ON_solvability_selection_must_be_DISC_trap_only")
        measured.add(key)
        if (
            row.get("model_id") != model_id
            or row.get("enable_thinking") is not True
            or policy.get("do_sample") is not False
            or policy.get("mode") != "greedy"
            or policy.get("use_cache") is not True
            or policy.get("head_dtype") != "torch.bfloat16"
            or row.get("generation_calls") != 1
            or row.get("generation_reused_noop") is not False
            or row.get("prompt") != lookup[cid]["question"] + " Give one number only.\nAnswer:"
        ):
            fail("Actual_greedy_native_ON_generation_required")
        expected_policy = {
            "mode": "greedy",
            "do_sample": False,
            "num_beams": 1,
            "seed": 42,
            "max_new_tokens": budget,
            "enable_thinking": True,
            "use_cache": True,
            "max_retries": 0,
            "sampling_parameters_applied": False,
            "head_dtype": "torch.bfloat16",
        }
        if policy != expected_policy or row.get("seed") != 42:
            fail("Exactly_bounded_greedy_native_ON_policy_required")
        generated, eos = row.get("generated_token_ids"), row.get("eos_token_ids")
        if (
            not isinstance(generated, list)
            or not generated
            or not isinstance(eos, list)
            or not eos
            or len(generated) > budget
            or len(generated) != row.get("output_tokens")
            or any(type(t) is not int for t in generated + eos)
        ):
            fail("Exact_ON_token_inventory_required")
        truncated = len(generated) == budget and generated[-1] not in eos
        exact(row.get("hit_max_tokens"), truncated, "Actual_ON_truncation_required")
        if row.get("valid_complete_answer") is True:
            raw = row.get("raw_text", "")
            if raw.count("</think>") != 1 or generated[-1] not in eos:
                fail("Finished_ON_answer_boundary_and_EOS_required")
            label = previous.numeric_label(
                raw.split("</think>", 1)[1],
                lookup[cid]["correct_answer"],
                lookup[cid]["lure_answer"],
            )
            exact(row.get("answer_label"), label, "Actual_finished_ON_numeric_label_required")
            if label == "correct":
                completed.add(cid)
        elif not truncated and row.get("answer_label") not in {"invalid", "other", "lure"}:
            fail("Explicit_incomplete_ON_status_required")
    desired = {
        (cid, budget) for cid, budgets in inventory["ON_budgets"].items() for budget in budgets
    }
    if measured != desired or set(inventory["ON_trap_case_ids"]) != {cid for cid, _ in desired}:
        fail("Exact_adaptive_ON_attempt_inventory_required")
    by_attempt = {
        (r["case_id"], r["effective_generation_policy"]["max_new_tokens"]): r for r in rows
    }
    for cid, budgets in inventory["ON_budgets"].items():
        if budgets not in ([1024], [1024, 2048]):
            fail("Prespecified_ON_budget_sequence_required")
        if len(budgets) == 2 and by_attempt[(cid, 1024)]["hit_max_tokens"] is not True:
            fail("Longer_ON_retry_only_after_actual_truncation")
    return completed


def physical_key(row):
    slot = row.get("slot_id")
    if not isinstance(slot, str) or not slot:
        fail("Unique_explicit_physical_slot_id_required")
    return slot


def audit_baselines(rows, lookup, model_id):
    """Exact cached logical aliases are not additional native generations."""
    by_id = {r["case_id"]: r for r in rows}
    aliases = 0
    for row in rows:
        if type(row.get("generation_calls")) is not int:
            fail("Actual_generation_call_count_requires_integer_not_boolean")
        if row.get("generation_calls") == 1:
            previous.audit_native_row(row, lookup[row["case_id"]], model_id)
            continue
        origin = by_id.get(row.get("generation_reused_from_case_id"))
        if (
            row.get("generation_calls") != 0
            or origin is None
            or origin.get("generation_calls") != 1
            or row.get("baseline_observations_not_independent") is not True
            or row.get("alias_source_generation_calls") != 1
            or any(
                row.get(k) != origin.get(k)
                for k in (
                    "prompt",
                    "correct_answer",
                    "lure_answer",
                    "prompt_token_ids",
                    "generated_token_ids",
                    "raw_text",
                    "first_head_logits",
                    "first_head_input_sha256",
                )
            )
        ):
            fail("Exact_prompt_gold_foil_native_alias_provenance_required")
        # This validation-only copy is never saved or counted as a new call.
        previous.audit_native_row(
            dict(row, generation_calls=1, generation_reused_noop=False),
            lookup[row["case_id"]],
            model_id,
        )
        aliases += 1
    return aliases


def verify_edit(row, lookup, model_id, baseline, *, identity=False):
    previous.audit_native_row(row, lookup[row["case_id"]], model_id)
    if (
        row.get("physical_prefill_hook_calls") != 1
        or row.get("actual_post_observer_calls") != 1
        or row.get("actual_BF16_replacement_verified") is not True
        or row.get("hooks_restored") is not True
        or any(
            not isinstance(row.get(k), str) or previous.SHA.fullmatch(row[k]) is None
            for k in ("actual_pre_sha256", "requested_post_sha256", "observed_post_sha256")
        )
        or row["requested_post_sha256"] != row["observed_post_sha256"]
        or not finite(row.get("actual_BF16_edit_l2"))
        or row["actual_BF16_edit_l2"] < 0
    ):
        fail("Actual_native_BF16_hook_and_post_observer_proof_required")
    if identity:
        before = baseline[row["case_id"]]
        if (
            row["actual_pre_sha256"] != row["observed_post_sha256"]
            or row["actual_BF16_edit_l2"] != 0
            or row.get("edit_noop") is not True
            or any(
                row[k] != before[k]
                for k in (
                    "prompt_token_ids",
                    "generated_token_ids",
                    "raw_text",
                    "first_head_logits",
                    "first_head_input_sha256",
                )
            )
        ):
            fail("Physical_identity_must_match_actual_native_baseline")
    elif row["actual_BF16_edit_l2"] == 0:
        before = baseline[row["case_id"]]
        if (
            row.get("edit_noop") is not True
            or row["actual_pre_sha256"] != row["observed_post_sha256"]
            or any(
                row[k] != before[k]
                for k in (
                    "generated_token_ids",
                    "raw_text",
                    "first_head_logits",
                    "first_head_input_sha256",
                )
            )
        ):
            fail("Zero_BF16_edit_must_replay_native_identity_not_fake_effect")
    elif (
        row.get("edit_noop") is not False or row["actual_pre_sha256"] == row["observed_post_sha256"]
    ):
        fail("Nonzero_BF16_edit_requires_actual_changed_state")


def verify_science(values, hashes, cases, config, phase, model, parent, control_cases):
    summary, progress = values["summary.json"], values["progress.json"]
    ledger = values["followup.json"]
    inventory = summary.get("planned_inventory")
    if not isinstance(inventory, dict):
        fail("Explicit_dynamic_phase_inventory_required")
    if (
        summary.get("status") != "completed_followup"
        or summary.get("stage") != "complete"
        or progress.get("status") != "completed_followup"
        or progress.get("stage") != "complete"
        or summary.get("phase") != phase
        or summary.get("failure") is not None
        or ledger.get("complete") is not True
        or ledger.get("phase") != phase
        or ledger.get("model_id") != config["model"]["id"]
        or ledger.get("dataset_sha256") != config["probe"]["dataset_sha256"]
        or summary.get("n_cases") != len(cases)
        or summary.get("model_id") != config["model"]["id"]
    ):
        fail("Completed_matching_followup_phase_and_inventory_required")
    complete = values["stage_complete.json"]
    if (
        complete.get("complete") is not True
        or complete.get("phase") != phase
        or complete.get("status") != "completed_followup"
        or complete.get("job") != JOB
    ):
        fail("Explicit_completed_phase_receipt_required")
    if (
        ledger.get("job") != JOB
        or ledger.get("source_run_name") != config["run"]["name"]
        or ledger.get("job_source_sha256") != config["provenance"]["job_source_sha256"]
        or ledger.get("native_proof") != values["native_proof.json"]
        or ledger.get("candidate_summaries") != values["candidates.json"]
    ):
        fail("Exact_source_run_native_proof_and_candidate_ledger_copies_required")
    if (
        complete.get("followup_sha256") != hashes["followup.json"]
        or complete.get("native_proof_sha256") != hashes["native_proof.json"]
    ):
        fail("Exact_completed_scientific_artifact_SHA_required")
    behavior, reasoning, interventions = (
        values[n] for n in ("behavior.json", "reasoning.json", "interventions.json")
    )
    if any(not isinstance(rows, list) for rows in (behavior, reasoning, interventions)):
        fail("Typed_phase_ledgers_required")
    for key, rows in (
        ("behavior", behavior),
        ("reasoning", reasoning),
        ("interventions", interventions),
    ):
        exact(ledger.get(key), rows, "Phase_ledger_copies_must_match")
    lookup = {c["case_id"]: c for c in cases}
    ids = [r.get("case_id") for r in behavior]
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(lookup)
        or set(ids) != set(inventory["baseline_case_ids"])
    ):
        fail("Exact_cohort_baseline_inventory_required")
    aliases = audit_baselines(behavior, lookup, config["model"]["id"])
    verify_native(values, model, config)
    layers = sorted(config["probe"].get("capture_layers", list(range(model["num_hidden_layers"]))))
    exact(
        ledger.get("captured_layers"), layers, "Exact_prespecified_native_capture_layers_required"
    )
    positions = values.get("region_token_positions.json")
    if not isinstance(positions, dict) or set(positions) != set(lookup):
        fail("Every_logical_case_requires_exact_native_semantic_token_positions")
    for cid, pos in positions.items():
        n_tokens = next(r["input_tokens"] for r in behavior if r["case_id"] == cid)
        if (
            not isinstance(pos, dict)
            or pos.get("last_prefill") != n_tokens - 1
            or any(type(v) is not int or not 0 <= v < n_tokens for v in pos.values())
        ):
            fail("Valid_native_prefill_semantic_positions_required")
    completed_on = verify_reasoning(reasoning, cases, config["model"]["id"], inventory)
    baseline = {r["case_id"]: r for r in behavior}
    identities = values["identity_checks.json"]["checks"]
    identity_slots = [physical_key(r) for r in identities]
    intervention_slots = [physical_key(r) for r in interventions]
    if (
        len(set(identity_slots)) != len(identity_slots)
        or set(identity_slots) != set(inventory["unconditional_identity_keys"])
        or len(set(intervention_slots)) != len(intervention_slots)
        or set(intervention_slots) != set(inventory["physical_intervention_keys"])
        or set(identity_slots) & set(intervention_slots)
    ):
        fail("Exact_unique_identity_and_intervention_slot_inventory_required")
    for row in identities:
        if row.get("arm") != "identity":
            fail("Identity_ledger_must_contain_physical_identity_only")
        verify_edit(row, lookup, config["model"]["id"], baseline, identity=True)
    for row in interventions:
        if row.get("status") == "unavailable":
            if row.get("generation_calls") != 0 or not row.get("reason"):
                fail("Unavailable_control_must_not_fake_generation_or_zero_effect")
        else:
            verify_edit(row, lookup, config["model"]["id"], baseline)
            before = baseline[row["case_id"]]
            exact(
                row.get("repair"),
                before["answer_label"] != "correct" and row["answer_label"] == "correct",
                "Actual_intervention_repair_must_match_native_baseline",
            )
            exact(
                row.get("harm"),
                before["answer_label"] == "correct" and row["answer_label"] != "correct",
                "Actual_intervention_harm_must_match_native_baseline",
            )
    current_off, inherited_off = (
        summary.get(k) for k in ("current_baselines_generated", "upstream_baselines_reused")
    )
    if any(type(v) is not int or v < 0 for v in (current_off, inherited_off)) or not (
        (inherited_off == 0 and current_off == len(behavior) - aliases)
        or (inherited_off == len(behavior) and current_off == 0)
    ):
        fail("Exact_current_vs_upstream_baseline_accounting_required")
    current_on = summary.get("current_reasoning_generations")
    inherited_on = summary.get("upstream_reasoning_reused", 0)
    if any(
        type(v) is not int or v < 0 for v in (current_on, inherited_on)
    ) or current_on + inherited_on != len(reasoning):
        fail("Exact_current_vs_upstream_ON_accounting_required")
    captures = values.get("capture_instrumentation.json", [])
    capture_rows = captures.get("rows", []) if isinstance(captures, dict) else captures
    if not isinstance(capture_rows, list):
        fail("Typed_capture_instrumentation_required")
    if inherited_off:
        if (
            parent is None
            or parent.get("behavior") != behavior
            or parent.get("reasoning") != reasoning
        ):
            fail("Reused_rows_must_match_exact_frozen_parent")
        if (
            values["native_proof.json"]["initial_weight_snapshot"]
            != parent["native_proof"]["initial_weight_snapshot"]
        ):
            fail("Reused_rows_require_exact_same_native_model_weights")
    capture_ids = [r.get("case_id") for r in capture_rows]
    if len(set(capture_ids)) != len(capture_ids) or set(capture_ids) != set(
        inventory.get("capture_case_ids", [])
    ):
        fail("Exact_native_prefill_capture_instrumentation_inventory_required")
    covered_capture_ids = []
    for row in capture_rows:
        before = baseline[row["case_id"]]
        policy = row.get("effective_generation_policy", {})
        if (
            row.get("generation_calls") != 1
            or row.get("parent_prefill_exactly_verified") is not True
            or row.get("output_tokens") != 1
            or policy.get("max_new_tokens") != 1
            or policy.get("do_sample") is not False
            or policy.get("enable_thinking") is not False
            or policy.get("head_dtype") != "torch.bfloat16"
            or policy.get("use_cache") is not True
            or any(
                row.get(k) != before.get(k)
                for k in ("prompt_token_ids", "first_head_input_sha256", "first_head_logits")
            )
        ):
            fail("Actual_one_token_recapture_must_match_original_native_head")
        covered = row.get("verified_parent_case_ids")
        if not isinstance(covered, list) or not covered or row["case_id"] not in covered:
            fail("Actual_recapture_alias_coverage_required")
        for cid in covered:
            before = baseline.get(cid)
            if before is None or any(
                row.get(k) != before.get(k)
                for k in ("prompt_token_ids", "first_head_input_sha256", "first_head_logits")
            ):
                fail("Every_reused_alias_must_match_actual_recaptured_native_head")
        covered_capture_ids.extend(covered)
    if len(covered_capture_ids) != len(set(covered_capture_ids)) or set(covered_capture_ids) != (
        set(lookup) if inherited_off else set()
    ):
        fail("Reused_behavior_requires_every_native_prefill_to_be_checked")
    controls = values.get("positive_control_behavior.json", [])
    control_ids = [r.get("case_id") for r in controls]
    if len(set(control_ids)) != len(control_ids) or set(control_ids) != set(
        inventory.get("control_case_ids", [])
    ):
        fail("Exact_positive_control_behavior_inventory_required")
    if controls:
        if phase != "lens_calibration":
            fail("Independent_concept_controls_only_in_calibration_phase")
        controls_lookup = {c["case_id"]: c for c in control_cases}
        if set(control_ids) != set(controls_lookup):
            fail("All_uploaded_positive_controls_must_be_measured")
        for row in controls:
            previous.audit_native_row(row, controls_lookup[row["case_id"]], config["model"]["id"])
    actual_calls = (
        current_off
        + current_on
        + len(identities)
        + sum(r.get("generation_calls", 0) for r in interventions)
        + len(capture_rows)
        + sum(r.get("generation_calls", 0) for r in controls)
    )
    exact(
        summary.get("actual_generation_calls"),
        actual_calls,
        "Actual_current_generation_calls_must_match",
    )
    exact(
        summary.get("current_baseline_aliases"),
        aliases if not inherited_off else 0,
        "Current_alias_rows_are_not_new_generations",
    )
    exact(
        summary.get("capture_instrumentation_calls"),
        len(capture_rows),
        "Actual_capture_call_count_must_match",
    )
    exact(summary.get("identity_check_count"), len(identities), "Identity_count_must_match")
    exact(
        summary.get("physical_intervention_slots"),
        len(interventions),
        "Physical_slot_count_must_match",
    )
    exact(summary.get("logical_baseline_rows"), len(behavior), "Logical_baseline_count_must_match")
    if phase == "clean_screen" and interventions:
        fail("Clean_screen_must_not_claim_unplanned_causal_interventions")
    if hashes.get("captured_states.pt") != ledger.get("captured_states_sha256"):
        fail("Captured_native_state_file_SHA_required")
    if summary != progress or any(ledger.get(k) != v for k, v in summary.items()):
        fail("Complete_summary_progress_and_followup_must_match")
    if complete.get("actual_generation_calls") != actual_calls:
        fail("Phase_completion_actual_generation_calls_must_match")
    for record in (summary, ledger, complete):
        if record.get("FINAL_TEST_opened") is not False:
            fail("No_FINAL_TEST_opened_in_followup")
    verify_eligible_inventory(ledger, behavior, completed_on, summary)
    verify_phase_scope(values, hashes, lookup, phase, config, interventions)
    return behavior, reasoning, interventions, completed_on


def verify_phase_scope(values, hashes, lookup, phase, config, interventions):
    """Do not promote readouts, donors or failed BF16 edits into feature evidence."""
    if phase == "causal_screen":
        pairs = {p["pair_id"]: p for p in values["followup.json"]["eligible_pairs"]}
        for row in interventions:
            cid, donor_id = row.get("case_id"), row.get("donor_case_id")
            case, donor = lookup.get(cid), lookup.get(donor_id)
            if (
                case is None
                or donor is None
                or case["split"] != "DISC"
                or donor["split"] != "DISC"
                or case["pair_id"] != donor["pair_id"]
                or case["pair_id"] not in pairs
                or row.get("whole_state_patch_not_feature") is not True
                or row.get("arm") not in {"clean_to_trap_donor", "trap_to_clean_donor"}
            ):
                fail("Donor_localization_requires_eligible_same_scenario_DISC_pair")
            pair = pairs[case["pair_id"]]
            wanted_ids = (
                (pair["trap"], pair["clean"])
                if row["arm"] == "clean_to_trap_donor"
                else (pair["clean"], pair["trap"])
            )
            if (cid, donor_id) != wanted_ids:
                fail("Donor_arm_must_match_actual_recipient_and_prespecified_clean_donor")
    elif phase in {"feature_scan", "direction_transfer"}:
        freeze = values.get("candidate_freeze.json", {})
        if (
            freeze.get("frozen_before_VALID_generation") is not True
            or freeze.get("fit_split") != "DISC"
            or freeze.get("VALID_used_for_selection_or_tuning") is not False
            or freeze.get("candidate_bank_sha256") != hashes.get("candidate_bank.pt")
            or not freeze.get("frozen_at_utc")
        ):
            fail("Candidate_bank_must_be_frozen_before_VALID_interventions")
        banks = values.get("candidate_bank_metadata.json")
        if not isinstance(banks, list):
            fail("Explicit_candidate_bank_metadata_required")
        by_id = {b["candidate_id"]: b for b in banks}
        if len(by_id) != len(banks):
            fail("Unique_frozen_candidate_bank_ids_required")
        disc_pairs = {p["pair_id"]: p for p in values["followup.json"]["eligible_pairs"]}
        for bank in banks:
            fitted = [disc_pairs.get(pid) for pid in bank["fit_pair_ids"]]
            if (
                not fitted
                or any(p is None for p in fitted)
                or len({p["family"] for p in fitted}) < 2
                or {p["primary_type"] for p in fitted} != {bank["primary_type"]}
                or set(bank["families"]) != {p["family"] for p in fitted}
            ):
                fail("Candidate_fit_requires_two_eligible_DISC_mechanisms_same_type")
        fixed = {}
        for row in interventions:
            bank, case = by_id.get(row.get("candidate_id")), lookup.get(row.get("case_id"))
            if (
                bank is None
                or case is None
                or case["split"] != "VALID"
                or case["primary_type"] != bank["primary_type"]
                or case["semantic_lineage"] in bank["families"]
                or row.get("layer") != bank["layer"]
            ):
                fail("Frozen_candidate_evaluation_must_be_disjoint_same_type_VALID")
            if row["arm"] == "fixed_candidate":
                fixed[(row["case_id"], row["candidate_id"], row["alpha"])] = row
            elif row["arm"] != "random_direction":
                fail("Candidate_evaluation_arm_must_be_fixed_or_random")
            if phase == "direction_transfer" and row["alpha"] != config["probe"]["direction_alpha"]:
                fail("Direction_dose_must_be_prespecified_not_VALID_selected")
        for row in interventions:
            if row["arm"] != "random_direction" or row.get("status") == "unavailable":
                continue
            target = fixed.get((row["case_id"], row["candidate_id"], row["alpha"]))
            norm = target.get("actual_BF16_edit_l2") if target else None
            if (
                not finite(norm)
                or norm <= 0
                or abs(row["actual_BF16_edit_l2"] - norm) / norm > 0.02
            ):
                fail("Random_control_requires_own_native_BF16_norm_match")
    elif phase == "lens_calibration":
        if interventions or values["candidates.json"]:
            fail("Lens_calibration_readout_is_not_causal_intervention")
        mapped = values.get("jlens_development_map.json")
        if not isinstance(mapped, list) or not mapped:
            fail("Actual_new_DISC_all_layer_lens_map_required")
        positions = values.get("region_token_positions.json")
        quality = values.get("lens_quality.json", {})
        if not isinstance(positions, dict) or not isinstance(quality.get("layers"), list):
            fail("Actual_semantic_positions_and_quality_layers_required")
        expected_keys = {
            (cid, row["layer"], region)
            for row in quality["layers"]
            for cid, case in lookup.items()
            if case["split"] == "DISC"
            for region in positions[cid]
        }
        keys = [(r.get("case_id"), r.get("layer"), r.get("region")) for r in mapped]
        if len(keys) != len(set(keys)) or set(keys) != expected_keys:
            fail("All_published_layers_all_DISC_semantic_positions_required")
        for row in mapped:
            if (
                lookup.get(row.get("case_id"), {}).get("split") != "DISC"
                or row.get("score_magnitude_is_causal_layer_importance") is not False
            ):
                fail("Lens_map_must_not_claim_causal_layer_importance")
            if row.get("available") is True:
                if (
                    row["correct_first_token_id"] == row["lure_first_token_id"]
                    or not finite(row.get("J_lure_minus_correct"))
                    or not finite(row.get("ordinary_lure_minus_correct"))
                ):
                    fail("Finite_available_distinct_answer_token_lens_contrasts_required")
            elif (
                row.get("available") is not False
                or row["correct_first_token_id"] != row["lure_first_token_id"]
                or row.get("reason") != "same_first_token_cannot_diagnose_answer_contrast"
            ):
                fail("Unavailable_lens_contrasts_require_explicit_reason")


def verify_eligible_inventory(ledger, behavior, completed_on, summary):
    eligible, unconfirmed = eligible_pairs(behavior, completed_on)
    all_expected = {p["pair_id"]: p for p in eligible + unconfirmed}
    expected = {p["pair_id"]: p for p in eligible}
    allowed_on_ids = {p["trap_case_id"] for p in all_expected.values()}
    if any(r["case_id"] not in allowed_on_ids for r in ledger["reasoning"]):
        fail("ON_attempts_must_come_from_DISC_behavior_candidates")
    for key, wanted in (("eligible_pairs", expected), ("behavioral_candidates", all_expected)):
        rows = ledger.get(key)
        if not isinstance(rows, list) or len(rows) != len(wanted):
            fail("Actual_DISC_eligibility_inventory_must_match")
        by_id = {r["pair_id"]: r for r in rows}
        if set(by_id) != set(wanted):
            fail("Actual_DISC_eligibility_inventory_must_match")
        for pid, record in by_id.items():
            target = wanted[pid]
            before = next(r for r in behavior if r["case_id"] == target["trap_case_id"])
            clean_lookup = {
                r["case_id"]: r for r in behavior if r["case_id"] in target["clean_case_ids"]
            }
            rank = {"explicit_referent": 0, "separated_facts": 1, "near_question": 2}
            selected_clean = min(
                clean_lookup,
                key=lambda cid: (rank.get(clean_lookup[cid].get("clean_style"), 99), cid),
            )
            if (
                record.get("trap") != target["trap_case_id"]
                or record.get("clean") != selected_clean
                or record.get("primary_type") != before["primary_type"]
                or record.get("family") != target["mechanism_family"]
                or record.get("error_stratum") != target["error_stratum"]
                or (
                    key == "eligible_pairs"
                    and record.get("completed_ON_solvability_verified") is not True
                )
            ):
                fail("Eligible_pairs_require_completed_correct_ON_and_correct_clean")
    exact(summary.get("eligible_pair_count"), len(expected), "Eligible_pair_count_must_match")
    exact(
        summary.get("behavioral_candidate_count"),
        len(all_expected),
        "Behavior_candidate_count_must_match",
    )
    exact(
        summary.get("eligible_families"),
        sorted({p["mechanism_family"] for p in eligible}),
        "Eligible_mechanism_family_count_must_match",
    )


def eligible_pairs(behavior, completed_on):
    groups = defaultdict(list)
    for row in behavior:
        if row["condition"] not in {"trap", "clean"}:
            continue
        groups[row["pair_id"]].append(row)
    eligible, unconfirmed = [], []
    for pair, rows in groups.items():
        originals = [
            r for r in rows if r.get("clean_style") == "original" or r["condition"] == "trap"
        ]
        if len(originals) != 1:
            fail("Exactly_one_original_per_scenario_required")
        original = originals[0]
        good_clean = [r for r in rows if r is not original and r["answer_label"] == "correct"]
        if (
            original["split"] == "DISC"
            and original.get("valid_complete_answer") is True
            and original["answer_label"] != "correct"
            and good_clean
        ):
            record = {
                "pair_id": pair,
                "trap_case_id": original["case_id"],
                "mechanism_family": original["semantic_lineage"],
                "error_stratum": previous.answer_category(original),
                "clean_case_ids": [r["case_id"] for r in good_clean],
            }
            (eligible if original["case_id"] in completed_on else unconfirmed).append(record)
    return eligible, unconfirmed


def intervention_counts(rows, baselines):
    before = {r["case_id"]: r for r in baselines}
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row.get("split"),
                row.get("semantic_lineage"),
                row.get("arm"),
                row.get("layer"),
                row.get("region"),
                row.get("candidate_id"),
                row.get("alpha"),
                row.get("random_direction_seed"),
                row.get("condition"),
            )
        ].append(row)
    output = []
    for key, selected in sorted(groups.items(), key=lambda item: str(item[0])):
        available = [r for r in selected if r.get("status") != "unavailable"]
        changed = [r for r in available if r["actual_BF16_edit_l2"] > 0]
        repairs = sum(
            before[r["case_id"]]["answer_label"] != "correct" and r["answer_label"] == "correct"
            for r in available
        )
        harms = sum(
            before[r["case_id"]]["answer_label"] == "correct" and r["answer_label"] != "correct"
            for r in available
        )
        output.append(
            {
                "split": key[0],
                "mechanism_family": key[1],
                "arm": key[2],
                "layer": key[3],
                "region": key[4],
                "candidate_id": key[5],
                "alpha": key[6],
                "seed": key[7],
                "condition": key[8],
                "planned_slots": len(selected),
                "available": len(available),
                "unavailable": len(selected) - len(available),
                "BF16_noop_generations": len(available) - len(changed),
                "valid_nonzero_edit_denominator": len(changed),
                "nonzero_before_correct": sum(
                    before[r["case_id"]]["answer_label"] == "correct" for r in changed
                )
                if changed
                else None,
                "nonzero_after_correct": sum(r["answer_label"] == "correct" for r in changed)
                if changed
                else None,
                "unique_recipient_cases": len({r["case_id"] for r in available}),
                "unique_scenario_pairs": len({before[r["case_id"]]["pair_id"] for r in available}),
                "repairs": repairs if available else None,
                "harms": harms if available else None,
                "before_correct": sum(
                    before[r["case_id"]]["answer_label"] == "correct" for r in available
                )
                if available
                else None,
                "after_correct": sum(r["answer_label"] == "correct" for r in available)
                if available
                else None,
                "repair_opportunities": sum(
                    before[r["case_id"]]["answer_label"] != "correct" for r in available
                )
                if available
                else None,
                "harm_opportunities": sum(
                    before[r["case_id"]]["answer_label"] == "correct" for r in available
                )
                if available
                else None,
                "repaired_designated_lure": sum(
                    before[r["case_id"]]["answer_label"] == "lure"
                    and r["answer_label"] == "correct"
                    for r in available
                )
                if available
                else None,
                "repaired_OTHER": sum(
                    before[r["case_id"]]["answer_label"] == "other"
                    and r["answer_label"] == "correct"
                    for r in available
                )
                if available
                else None,
                "after_designated_lure": sum(r["answer_label"] == "lure" for r in available)
                if available
                else None,
                "after_OTHER": sum(r["answer_label"] == "other" for r in available)
                if available
                else None,
                "actual_nonzero_edits": sum(r["actual_BF16_edit_l2"] > 0 for r in available),
            }
        )
    return output


def intervention_sampling(rows):
    """Repeated layer/region conditions are not new independent scenarios."""
    measured = [r for r in rows if r.get("status") != "unavailable"]
    donors = [r for r in measured if r.get("arm") in {"clean_to_trap_donor", "trap_to_clean_donor"}]
    repaired = [r for r in donors if r.get("repair") is True]
    ordinary = [r for r in measured if r.get("condition") == "ordinary"]
    return {
        "available_generation_conditions": len(measured),
        "unavailable_no_generation_conditions": len(rows) - len(measured),
        "valid_nonzero_edit_conditions": sum(r["actual_BF16_edit_l2"] > 0 for r in measured),
        "BF16_noop_generation_conditions": sum(r["actual_BF16_edit_l2"] == 0 for r in measured),
        "donor_generation_conditions": len(donors),
        "donor_unique_scenarios": len({r["pair_id"] for r in donors}),
        "donor_unique_recipient_inputs": len({r["case_id"] for r in donors}),
        "donor_repair_conditions": len(repaired) if donors else None,
        "donor_repaired_unique_scenarios": len({r["pair_id"] for r in repaired})
        if donors
        else None,
        "donor_repaired_unique_recipient_inputs": len({r["case_id"] for r in repaired})
        if donors
        else None,
        "ordinary_control_generation_conditions": len(ordinary),
        "ordinary_harm_conditions": sum(r["harm"] for r in ordinary) if ordinary else None,
        "ordinary_harmed_unique_inputs": len({r["case_id"] for r in ordinary if r["harm"]})
        if ordinary
        else None,
        "conditions_are_not_independent_scenarios": True,
    }


def direction_layer_selection(config, parent):
    if config["probe"]["phase"] != "direction_transfer":
        return None
    selected = config["probe"].get("direction_layers")
    if selected is None:
        return {
            "origin": "model_depth_default_fallback_not_causal_identification",
            "interpretation_ko": "모델 깊이에 따른 기본 층입니다. "
            "인과적으로 확인된 층을 뜻하지 않습니다.",
        }
    by_layer = defaultdict(set)
    for row in (parent or {}).get("interventions", []):
        if (
            row.get("arm") == "clean_to_trap_donor"
            and row.get("region") == "last_prefill"
            and row.get("repair") is True
        ):
            by_layer[row["layer"]].add(row["context"])
    ranked = sorted(by_layer, key=lambda layer: (-len(by_layer[layer]), layer))[:3]
    source_matched = bool(ranked) and selected == ranked
    return {
        "layers": selected,
        "origin": "DISC_donor_repair_ranked_before_VALID"
        if source_matched
        else "explicit_config_before_VALID_not_causal_proof",
        "interpretation_ko": (
            "DISC 상태 교체에서 답이 교정된 층을 탐색 후보로 선택했습니다. "
            "특징의 원인이 확정된 층은 아닙니다."
        )
        if source_matched
        else "설정에서 사전 지정한 층입니다. 인과적으로 확인된 층이라는 주장은 하지 않습니다.",
    }


def verified_input_stamp(run, hashes):
    """Detect changes to already checked inputs during one report invocation."""
    paths = [
        run / name
        for name in (
            "config.toml",
            "collection_receipt.json",
            "collection_status.json",
            "exec_status.json",
            "source_upload_receipt.json",
            "source.zip",
            "artifacts.zip",
        )
    ]
    paths.extend(run / "artifacts" / name for name in sorted(hashes))
    stamp = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            fail("Verified_input_changed_during_report")
        info = path.stat()
        stamp.append(
            (
                str(path),
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
                info.st_ino,
                info.st_dev,
                info.st_mode,
            )
        )
    return tuple(stamp)


def audit_run(run_dir, *, root=ROOT, seen=(), _memo=None):
    """Fresh invocation; a private memo only shares parents within this call/report.

    No persistent/disk checksum cache is consulted. The first verification still
    checks every ZIP byte, CRC and source hash. Reuse requires unchanged file
    identities and timestamps; failures and partial runs are never memoized.
    """
    if _memo is None:
        _memo = {}
    entry = {
        "run_dir": str(run_dir),
        "FULL_verified": False,
        "native_proof_verified": False,
        "verified": False,
        "status": "incomplete_or_unavailable",
        "counts": None,
        "paired_counts": None,
    }
    try:
        run = previous.canonical_run(str(run_dir), root=root)
        if run in seen:
            fail("Upstream_source_cycle_forbidden")
        cached = _memo.get(run)
        if cached is not None:
            original, stamp = cached
            if verified_input_stamp(run, original["artifact_sha256"]) != stamp:
                fail("Verified_input_changed_during_report")
            # The report only appends top-level scheduler/proof fields.
            return dict(original)
        config, phase, round_number, values, hashes, receipt = verify_full(run)
        cases, model, dataset, parent, controls = verify_source(run, config, values)
        parent_audit = None
        if parent is not None:
            provenance = config["provenance"]
            parent_audit = audit_run(
                provenance["parent_source_run_dir"], root=root, seen=(*seen, run), _memo=_memo
            )
            if (
                parent_audit.get("verified") is not True
                or parent_audit["archive_sha256"] != provenance["parent_source_archive_sha256"]
                or parent_audit["run_name"] != parent.get("source_run_name")
            ):
                fail("Frozen_parent_requires_independent_complete_FULL_source_audit")
            original_parent_path = (
                previous.canonical_run(provenance["parent_source_run_dir"], root=root)
                / "artifacts/followup.json"
            )
            original_parent_bytes = original_parent_path.read_bytes()
            verify_frozen_parent_content(
                original_parent_bytes, parent, parent_audit["artifact_sha256"]["followup.json"]
            )
        behavior, reasoning, interventions, completed = verify_science(
            values, hashes, cases, config, phase, model, parent, controls
        )
        eligible, unconfirmed = eligible_pairs(behavior, completed)
        lens_quality = None
        if phase == "lens_calibration":
            lens_quality = previous.lens_diagnostics(values, config, run)
            # These are twelve scenarios from six templates, not twelve
            # independent mechanisms; the legacy helper's label is not reused.
            lens_quality["planned_scenario_pairs"] = lens_quality.pop("planned_independent_pairs")
            lens_quality.pop("counts_are_independent_pairs_not_regions_or_layers", None)
            lens_quality["control_template_count"] = len({c["concept_family"] for c in controls})
            lens_quality["counts_are_scenario_pairs_not_independent_mechanisms"] = True
            quality = values["lens_quality.json"]
            for layer in quality["layers"]:
                n = layer["complete_paired_units"]
                expected_gate = (
                    n >= 8
                    and layer["jlens_both_correct_pairs"] / n >= 0.75
                    and layer["jlens_both_correct_pairs"] >= layer["ordinary_both_correct_pairs"]
                )
                exact(
                    layer.get("eligible"),
                    expected_gate,
                    "Prespecified_lens_control_gate_must_match",
                )
            passed = any(
                layer["eligible"]
                and layer["layer"] < len(values["followup.json"]["captured_layers"]) - 2
                for layer in quality["layers"]
            )
            exact(quality.get("passed"), passed, "Overall_lens_quality_gate_must_match")
        entry.update(
            FULL_verified=True,
            native_proof_verified=True,
            verified=True,
            status="verified_completed_followup",
            model_id=config["model"]["id"],
            phase=phase,
            round=round_number,
            dataset_sha256=config["probe"]["dataset_sha256"],
            run_name=config["run"]["name"],
            run_dir=str(run.relative_to(root)),
            archive_sha256=receipt["archive_sha256"],
            artifact_sha256=hashes,
            source_sha256=previous.sha_file(run / "source.zip"),
            source_job_sha256=config["provenance"]["job_source_sha256"],
            counts=counts(behavior),
            paired_counts=paired_counts(behavior),
            input_count=len(behavior),
            scenario_count=len({c["pair_id"] for c in cases if c["condition"] != "ordinary"}),
            all_distinct_pair_ids=len({c["pair_id"] for c in cases}),
            ordinary_control_scenario_count=len(
                {c["pair_id"] for c in cases if c["condition"] == "ordinary"}
            ),
            mechanism_family_count=len(
                {c["semantic_lineage"] for c in cases if c["condition"] != "ordinary"}
            ),
            ordinary_control_inputs=sum(c["condition"] == "ordinary" for c in cases),
            known_anchor_inputs=sum(c.get("known_repo_anchor") is True for c in cases),
            split_inputs=dict(Counter(c["split"] for c in cases)),
            parent_archive_sha256=parent_audit["archive_sha256"] if parent_audit else None,
            original_parent_FULL_member_sha256=parent_audit["artifact_sha256"]["followup.json"]
            if parent_audit
            else None,
            uploaded_frozen_parent_sha256=config["probe"].get("parent_result_sha256"),
            frozen_parent_exact_JSON_content_verified=parent_audit is not None,
            eligible_pairs=eligible,
            ON_unconfirmed_pairs=unconfirmed,
            qualified_mechanism_families=sorted({r["mechanism_family"] for r in eligible}),
            interventions=intervention_counts(interventions, behavior),
            intervention_sampling=intervention_sampling(interventions),
            direction_layer_selection=direction_layer_selection(config, parent),
            scientific_summary=values["summary.json"],
            timings=values["timings.json"],
            baseline_generation_seconds=sum(
                r["elapsed_seconds"] for r in behavior if r["generation_calls"] == 1
            ),
            baseline_median_seconds=statistics.median(
                r["elapsed_seconds"] for r in behavior if r["generation_calls"] == 1
            ),
            current_generation_calls=values["summary.json"]["actual_generation_calls"],
            lens_quality=lens_quality,
            phase_ledgers={
                "behavior": behavior,
                "reasoning": reasoning,
                "interventions": interventions,
                "candidates": values["candidates.json"],
            },
            raw_result_path=str((run / "artifacts/followup.json").relative_to(root)),
            fresh_tensor_audit_performed=False,
        )
        _memo[run] = (dict(entry), verified_input_stamp(run, hashes))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        ZeroDivisionError,
        zipfile.BadZipFile,
    ) as exc:
        entry.update(
            FULL_verified=False,
            native_proof_verified=False,
            verified=False,
            counts=None,
            paired_counts=None,
        )
        entry["status"] = (
            "incomplete_artifacts"
            if isinstance(exc, FileNotFoundError)
            else "verification_failed_or_incomplete"
        )
        entry["error_class"] = type(exc).__name__
        code = str(exc)
        entry["error_code"] = (
            code
            if re.fullmatch(r"[A-Za-z0-9_]{1,160}", code)
            else "validation_failure_details_not_public"
        )
    return entry


def main_screen_cohort(entries):
    """Prefer one same-SHA round with all four models, never mix cohorts."""
    groups = defaultdict(list)
    for entry in entries:
        if entry["FULL_verified"] and entry["phase"] == "clean_screen":
            groups[(entry["round"], entry.get("dataset_sha256", ""))].append(entry)
    complete = {
        key: group
        for key, group in groups.items()
        if len(group) == 4 and {e["model_id"] for e in group} == set(previous.MODELS)
    }
    chosen = max(complete) if complete else max(groups, default=None)
    selected = groups[chosen] if chosen is not None else []
    return selected, {
        "round": chosen[0] if chosen else None,
        "dataset_sha256": chosen[1] if chosen else None,
        "all_four_models_complete_same_dataset": chosen in complete,
        "completed_models": sorted({e["model_id"] for e in selected}),
        "completed_model_count": len({e["model_id"] for e in selected}),
        "newer_partial_cohorts": [
            {
                "round": key[0],
                "dataset_sha256": key[1],
                "completed_model_count": len({e["model_id"] for e in group}),
                "completed_models": sorted({e["model_id"] for e in group}),
            }
            for key, group in sorted(groups.items())
            if chosen is not None and key[0] > chosen[0] and key not in complete
        ],
        "cohorts_pooled": False,
    }


def candidate_grid_summary(entries, main):
    """Recount each frozen policy; never pick a winner on VALID outputs.

    Random directions compare exactly the same actually changed input cases,
    with the policy's own verified BF16 norm. Noops and unavailable slots are
    retained in coverage counts but excluded from the edit-effect denominator.
    """
    policies = []

    def metrics(rows, before):
        if not rows:
            return None
        repairs = sum(
            before[r["case_id"]]["answer_label"] != "correct" and r["answer_label"] == "correct"
            for r in rows
        )
        harms = sum(
            before[r["case_id"]]["answer_label"] == "correct" and r["answer_label"] != "correct"
            for r in rows
        )
        return {
            "nonzero_edit_inputs": len(rows),
            "scenario_pairs": len({before[r["case_id"]]["pair_id"] for r in rows}),
            "mechanism_families": sorted({before[r["case_id"]]["semantic_lineage"] for r in rows}),
            "before_correct": sum(before[r["case_id"]]["answer_label"] == "correct" for r in rows),
            "after_correct": sum(r["answer_label"] == "correct" for r in rows),
            "repairs": repairs,
            "harms": harms,
            "net_correct_gain": repairs - harms,
        }

    def nonzero(row):
        return row.get("status") != "unavailable" and row["actual_BF16_edit_l2"] > 0

    for entry in entries:
        if (
            not entry["FULL_verified"]
            or entry.get("phase") not in {"feature_scan", "direction_transfer"}
            or entry["round"] != main["round"]
            or entry.get("dataset_sha256", "") != main["dataset_sha256"]
        ):
            continue
        ledger = entry.get("phase_ledgers", {})
        before = {r["case_id"]: r for r in ledger.get("behavior", [])}
        groups = defaultdict(list)
        for row in ledger.get("interventions", []):
            if row.get("split") == "VALID" and row.get("arm") in {
                "fixed_candidate",
                "random_direction",
            }:
                groups[
                    (
                        row["candidate_id"],
                        row["layer"],
                        row["region"],
                        row["alpha"],
                        row.get("context"),
                    )
                ].append(row)
        for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
            fixed = [r for r in rows if r["arm"] == "fixed_candidate"]
            changed = {r["case_id"]: r for r in fixed if nonzero(r)}
            if len({r["case_id"] for r in fixed}) != len(fixed):
                fail("Unique_case_per_frozen_candidate_policy_required")
            core = [r for r in changed.values() if r["condition"] != "ordinary"]
            ordinary = [r for r in changed.values() if r["condition"] == "ordinary"]
            controls = defaultdict(list)
            for row in rows:
                if row["arm"] == "random_direction":
                    controls[row["random_direction_seed"]].append(row)
            control_stats = []
            for seed, selected in sorted(controls.items()):
                matched = []
                for row in selected:
                    if not nonzero(row):
                        continue
                    target = changed.get(row["case_id"])
                    if (
                        target is None
                        or abs(row["actual_BF16_edit_l2"] - target["actual_BF16_edit_l2"])
                        / target["actual_BF16_edit_l2"]
                        > 0.02
                    ):
                        fail("Metric_control_requires_same_case_verified_nonzero_norm_match")
                    matched.append(row)
                if len({r["case_id"] for r in matched}) != len(matched):
                    fail("Unique_case_per_candidate_random_seed_required")
                matched_core = [r for r in matched if r["condition"] != "ordinary"]
                matched_ordinary = [r for r in matched if r["condition"] == "ordinary"]
                control_stats.append(
                    {
                        "seed": seed,
                        "planned_slots": len(selected),
                        "unavailable_no_generation": sum(
                            r.get("status") == "unavailable" for r in selected
                        ),
                        "core_VALID": metrics(matched_core, before),
                        "same_case_fixed_core_VALID": metrics(
                            [changed[r["case_id"]] for r in matched_core], before
                        ),
                        "ordinary_VALID": metrics(matched_ordinary, before),
                        "same_case_fixed_ordinary_VALID": metrics(
                            [changed[r["case_id"]] for r in matched_ordinary], before
                        ),
                    }
                )
            policies.append(
                {
                    "model_id": entry["model_id"],
                    "round": entry["round"],
                    "dataset_sha256": entry["dataset_sha256"],
                    "phase": entry["phase"],
                    "candidate_id": key[0],
                    "layer": key[1],
                    "region": key[2],
                    "alpha": key[3],
                    "context": key[4],
                    "planned_fixed_inputs": len(fixed),
                    "BF16_noop_fixed_inputs": sum(
                        r.get("status") != "unavailable" and r["actual_BF16_edit_l2"] == 0
                        for r in fixed
                    ),
                    "unavailable_fixed_inputs": sum(
                        r.get("status") == "unavailable" for r in fixed
                    ),
                    "core_VALID": metrics(core, before),
                    "ordinary_VALID": metrics(ordinary, before),
                    "norm_matched_random_controls": control_stats,
                    "winner_selected_on_VALID": False,
                    "FINAL_TEST_validated": False,
                }
            )

    def value_range(items, field):
        actual = [item[field] for item in items if item is not None]
        return [min(actual), max(actual)] if actual else None

    core = [p["core_VALID"] for p in policies]
    ordinary = [p["ordinary_VALID"] for p in policies]
    random = [r["core_VALID"] for p in policies for r in p["norm_matched_random_controls"]]
    same_case_fixed = [
        r["same_case_fixed_core_VALID"] for p in policies for r in p["norm_matched_random_controls"]
    ]
    return {
        "scope": "prespecified_candidate_grid_exploration_not_final_validation",
        "round": main["round"],
        "dataset_sha256": main["dataset_sha256"],
        "candidate_policy_count": len(policies),
        "core_VALID_measured_policy_count": sum(m is not None for m in core),
        "ordinary_VALID_measured_policy_count": sum(m is not None for m in ordinary),
        "policies": policies,
        "core_VALID_repair_range": value_range(core, "repairs"),
        "core_VALID_harm_range": value_range(core, "harms"),
        "core_VALID_net_correct_gain_range": value_range(core, "net_correct_gain"),
        "ordinary_VALID_harm_range": value_range(ordinary, "harms"),
        "same_case_norm_matched_RD_net_gain_range": value_range(random, "net_correct_gain"),
        "same_case_fixed_candidate_net_gain_range": value_range(
            same_case_fixed, "net_correct_gain"
        ),
        "effect_denominator_excludes_BF16_noop_and_unavailable": True,
        "ordinary_and_core_may_have_different_frozen_candidate_ids": True,
        "different_policy_outputs_not_pooled": True,
        "selected_winner": None,
        "FINAL_TEST_validated": False,
    }


def candidate_grid_sentence(summary):
    def span(values, signed=False):
        if values is None:
            return "미확인"

        def label(value):
            return f"+{value}" if signed and value > 0 else str(value)

        return label(values[0]) if values[0] == values[1] else "~".join(map(label, values))

    return (
        "후보 격자의 VALID 입력: 교정 "
        + span(summary["core_VALID_repair_range"])
        + "·손상 "
        + span(summary["core_VALID_harm_range"])
        + "·정답 순증 "
        + span(summary["core_VALID_net_correct_gain_range"], signed=True)
        + "; 별도 일반문제 평가 후보의 손상 "
        + span(summary["ordinary_VALID_harm_range"])
        + "; 같은 문항·같은 크기 무작위 대조 순증 "
        + span(summary["same_case_norm_matched_RD_net_gain_range"], signed=True)
        + "(대응 후보 "
        + span(summary["same_case_fixed_candidate_net_gain_range"], signed=True)
        + "). 실제 비제로 변경만 센 후보별 탐색 범위이며, 최종 검증 전입니다. "
    )


def five_lines(entries):
    valid = [e for e in entries if e["FULL_verified"]]
    missing = len(entries) - len(valid)
    screens, main = main_screen_cohort(entries)
    latest_round = main["round"]
    newer_partial = "; ".join(
        f"r{g['round']} {g['completed_model_count']}/4모델" for g in main["newer_partial_cohorts"]
    )
    unique = {e["model_id"]: e for e in screens}
    original, comparisons, eligibility = [], [], []
    for mid in previous.MODELS:
        e = unique.get(mid)
        if e is None:
            continue
        short = mid.split("Qwen3.5-")[-1]
        selected = [g for g in e["counts"] if g["condition"] == "trap"]
        original.append(
            f"{short} {sum(g['correct'] for g in selected)}/{sum(g['cases'] for g in selected)}"
        )
        comparisons.append(
            f"{short} 교정 {sum(g['rescues'] for g in e['paired_counts'])}"
            f"·손상 {sum(g['hurts'] for g in e['paired_counts'])}"
        )
        eligibility.append(
            f"{short} {len(e['eligible_pairs'])}시나리오/"
            f"{len(e['qualified_mechanism_families'])}규칙"
        )
    steering = [
        e
        for e in valid
        if e["phase"] in {"feature_scan", "direction_transfer"}
        and e["round"] == latest_round
        and e.get("dataset_sha256", "") == main["dataset_sha256"]
    ]
    actual = sum(
        g["actual_nonzero_edits"]
        for e in steering
        for g in e["interventions"]
        if g["arm"] == "fixed_candidate"
    )
    candidate_grid = candidate_grid_summary(entries, main)
    donor_runs = {}
    for entry in valid:
        if entry["phase"] == "causal_screen" and entry.get("intervention_sampling", {}).get(
            "donor_generation_conditions", 0
        ):
            current = donor_runs.get(entry["model_id"])
            if current is None or entry["round"] > current["round"]:
                donor_runs[entry["model_id"]] = entry
    donor_parts = []
    for mid in previous.MODELS:
        entry = donor_runs.get(mid)
        if entry is not None:
            sampling = entry["intervention_sampling"]
            donor_parts.append(
                f"r{entry['round']} {mid.split('Qwen3.5-')[-1]} "
                f"{sampling['donor_repaired_unique_scenarios']}/{sampling['donor_unique_scenarios']}시나리오"
                f"({sampling['donor_repair_conditions']}교정 조건)"
            )
    return [
        f"전체 파일·계산 검증 통과 {len(valid)}/{len(entries)}실행; "
        f"미완료·실패·미확인 {missing}실행은 정답 0개로 세지 않았습니다."
        + (f" 이후 부분 라운드: {newer_partial}(별도 표)." if newer_partial else ""),
        (
            f"최근 4모델 완료 라운드 {latest_round}: 원문 정답 "
            if latest_round is not None and main["all_four_models_complete_same_dataset"]
            else f"4모델 비교 미완성 라운드 {latest_round}"
            f"({main['completed_model_count']}/4모델): 원문 정답 "
            if latest_round is not None
            else "원문 정답 "
        )
        + (
            "; ".join(original)
            if original
            else "미확인. 다른 라운드·이전 파일럿은 합치지 않았습니다."
        ),
        "고정 대조표현: "
        + (
            "; ".join(comparisons) + ". 여러 표현의 비교 건수이며 독립 규칙 수가 아닙니다."
            if comparisons
            else "교정·손상 미측정."
        ),
        "완성 추론으로 적격 확인: "
        + ("; ".join(eligibility) + ". 잘린 추론은 미확인입니다." if eligibility else "미측정."),
        ("상태 교체로 교정된 사례: " + "; ".join(donor_parts) + ". " if donor_parts else "")
        + (
            candidate_grid_sentence(candidate_grid)
            if actual > 0
            else "후보 검토는 완료됐지만 검증된 실제 특징·방향 변경은 없습니다"
            "(미실행·무변경은 별도 표). "
            if steering
            else "특징·방향 개입은 아직 검증된 실행이 없습니다. "
        )
        + "표현 개선·중간 읽기는 특징의 원인 증거가 아니며, "
        "규칙을 분리한 검증과 무작위 대조가 다음 기준입니다.",
    ]


def report(state_path=None, *, root=ROOT):
    started = time.perf_counter()
    state_observed_at = datetime.now(UTC)
    state_path = Path(state_path) if state_path else OUTPUT / "state.json"
    state = previous.read_json(state_path) if state_path.is_file() else {}
    entries, audit_memo = [], {}
    for job_id, job in state.get("jobs", {}).items():
        if not isinstance(job, dict):
            fail("Typed_scheduler_jobs_required")
        checked = (
            audit_run(job["run_dir"], root=root, _memo=audit_memo)
            if job.get("run_dir")
            else {
                "FULL_verified": False,
                "native_proof_verified": False,
                "status": "running_waiting_for_collection"
                if job.get("status") == "running"
                else "pending_no_run",
            }
        )
        checked.update(job_id=job_id, scheduler_status=job.get("status", "unknown"))
        if checked["FULL_verified"]:
            checked["recorded_supplemental_cpu_evidence"] = supplemental_evidence(
                checked, root=root
            )
        entries.append(checked)
    verified = [e for e in entries if e["FULL_verified"]]
    cohorts = defaultdict(list)
    for entry in verified:
        cohorts[(entry["dataset_sha256"], entry["round"], entry["phase"])].append(entry["job_id"])
    now = datetime.now(UTC)
    return {
        "schema_version": 1,
        "generated_at_utc": now.isoformat(),
        "state_observed_at_utc": state_observed_at.isoformat(),
        "generated_at_kst": now.astimezone(timezone(timedelta(hours=9))).isoformat(),
        "status": "verified_completed"
        if entries and len(verified) == len(entries)
        else "partial_failed_or_pending",
        "scope": "followup_development_only",
        "runs": entries,
        "completed_count": len(verified),
        "pending_failed_or_unavailable_count": len(entries) - len(verified),
        "scheduler_status_counts": dict(Counter(e["scheduler_status"] for e in entries)),
        "validation_status_counts": dict(Counter(e["status"] for e in entries)),
        "audit_memo_scope": "fresh_single_report_invocation_only_no_persistent_cache",
        "distinct_complete_runs_fully_audited_this_report": len(audit_memo),
        "scheduler_failed_but_FULL_science_verified": sum(
            e["FULL_verified"] and e["scheduler_status"] == "failed" for e in entries
        ),
        "cohorts_not_pooled": [
            {"dataset_sha256": k[0], "round": k[1], "phase": k[2], "jobs": v}
            for k, v in cohorts.items()
        ],
        "deadline": state.get("deadline"),
        "deadline_cutoff_report": cutoff_reached(state.get("deadline"), now),
        "audit_processing_seconds": time.perf_counter() - started,
        "supervisor_status": state.get("supervisor_status"),
        "five_line_summary": five_lines(entries),
        "main_four_model_comparison": main_screen_cohort(entries)[1],
        "main_candidate_grid_effects": candidate_grid_summary(
            entries, main_screen_cohort(entries)[1]
        ),
        "prior_context_only": {
            "path": "results/analysis/presentation/2026-10-10/jlens_generalization_final.json",
            "pooled_with_followup": False,
        },
        "limits": [
            "DISC는 탐색용, VALID는 규칙을 분리한 검증용입니다. "
            "VALID로 표현·층·세기를 고르지 않으며 최종 TEST나 넓은 일반화를 주장하지 않습니다.",
            "이전에 분석한 고양이·경주 등 앵커는 익숙한 사례입니다. "
            "처음 보는 문제에서의 일반화로 세지 않습니다.",
            "같은 규칙의 숫자·이야기 변형은 독립 메커니즘이 아닙니다.",
            "서로 다른 규칙 라벨도 일부 원리가 겹칠 수 있습니다. "
            "라벨 수만으로 독립 원인이나 넓은 일반화를 입증하지 않습니다.",
            "기본 출력, 표현 교정, 상태 개입, SAE 특징, 공통 방향을 서로 구분합니다.",
            "SAE 여러 후보·세기의 결과는 고정한 후보 격자의 검증입니다. "
            "VALID 최고 점수를 골라 성공한 단일 정책으로 보고하지 않습니다.",
            "중간 읽기값만으로 원인이나 실제 효과를 주장하지 않습니다.",
            "J-Lens 대조 12쌍은 6계산 템플릿의 시나리오입니다. "
            "여러 층·위치를 측정했다고 독립 문제군 수가 늘지는 않습니다.",
            "이 리포트는 저장된 텐서의 독립 재계산을 수행하지 않았습니다.",
            "GPU 작업 내부 측정 시간은 부팅·설치·대기·회수를 포함하지 않습니다.",
        ],
    }


def cutoff_reached(deadline, now):
    if os.environ.get("MINDSCOPEX_FOLLOWUP_FINAL") == "1":
        return True
    if deadline is None:
        return False
    moment = datetime.fromisoformat(str(deadline).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        fail("Deadline_requires_explicit_timezone")
    return now >= moment


def supplemental_evidence(entry, *, root=ROOT):
    """Link existing source-bound CPU audits; this reporter does not rerun tensors."""
    directory = root / "results/analysis/jlens_followup_20261010"
    auditor = root / "scripts/audit_jlens_followup_tensors_20261010.py"
    if not auditor.is_file():
        return []
    records = []
    for path in sorted(directory.glob("tensor_audit_*.json")):
        try:
            proof = previous.read_json(path)
            if (
                proof.get("status") != "supplemental_saved_tensor_audit_passed"
                or proof.get("fresh_saved_tensor_audit_passed") is not True
                or proof.get("observed_post_tensor_reaudit_performed") is not False
                or proof.get("independent_head_input_tensor_audit_performed") is not False
                or proof.get("auditor_source_sha256") != previous.sha_file(auditor)
                or proof.get("run_name") != entry["run_name"]
                or proof.get("archive_sha256") != entry["archive_sha256"]
                or proof.get("captured_states_sha256")
                != entry["artifact_sha256"]["captured_states.pt"]
                or proof.get("model_id") != entry["model_id"]
                or proof.get("dataset_sha256") != entry["dataset_sha256"]
            ):
                continue
            records.append(
                {
                    "path": str(path.relative_to(root)),
                    "sha256": previous.sha_file(path),
                    "presentation_proof_path": "proofs/" + path.name,
                    "stored_record_matches_current_source_and_archive": True,
                    "saved_BF16_vectors_checked": proof["finite_BF16_vectors_checked"],
                    "reporter_recomputed_tensors": False,
                    "unsaved_observer_post_independently_recomputed": False,
                    "unsaved_head_input_independently_recomputed": False,
                }
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            continue
    return records


def render_html(data):
    def esc(value):
        return html.escape(str(value))

    def table(headers, body):
        head = "".join(f"<th>{esc(c)}</th>" for c in headers)
        rows = "".join(
            "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in body
        )
        return f"<div class='scroll'><table><tr>{head}</tr>{rows}</table></div>"

    summary = "".join(f"<li>{esc(line)}</li>" for line in data["five_line_summary"])
    rows, pairs, execution, timing, effects, scope, lenses, evidence_links, sampling, directions = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for e in data["runs"]:
        execution.append(
            [e.get("job_id"), e["scheduler_status"], e["status"], e.get("error_code", "검증 통과")]
        )
        if not e["FULL_verified"]:
            continue
        name = e["model_id"].split("Qwen3.5-")[-1]
        runlabel = f"r{e['round']:02d} {e['phase']}"
        stats = e["scientific_summary"]
        for proof in e.get("recorded_supplemental_cpu_evidence", []):
            evidence_links.append(
                f"<li>{esc(name)} · "
                f"저장 BF16 벡터 {proof['saved_BF16_vectors_checked']:,}개 · "
                f"<a href='{esc(proof['presentation_proof_path'])}'>CPU 재검산 기록</a></li>"
            )
        details = stats["phase_details"]
        sampled = e["intervention_sampling"]
        donor_n = sampled["donor_unique_scenarios"]
        ordinary_n = sampled["ordinary_control_generation_conditions"]
        sampling.append(
            [
                name,
                runlabel,
                sampled["available_generation_conditions"],
                sampled["valid_nonzero_edit_conditions"],
                sampled["BF16_noop_generation_conditions"],
                sampled["unavailable_no_generation_conditions"],
                sampled["donor_generation_conditions"],
                f"{sampled['donor_repaired_unique_scenarios']}/{donor_n}" if donor_n else "미측정",
                sampled["donor_repair_conditions"] if donor_n else "미측정",
                sampled["donor_unique_recipient_inputs"],
                ordinary_n,
                sampled["ordinary_harmed_unique_inputs"] if ordinary_n else "미측정",
            ]
        )
        direction = e.get("direction_layer_selection")
        if direction is not None:
            directions.append(
                [
                    name,
                    runlabel,
                    direction.get("layers", "모델 깊이 기본값"),
                    direction["interpretation_ko"],
                ]
            )
        scope.append(
            [
                name,
                runlabel,
                e["input_count"],
                e["scenario_count"],
                e["mechanism_family_count"],
                e["known_anchor_inputs"],
                "/".join(f"{k}:{v}" for k, v in e["split_inputs"].items()),
                details.get("status", "미측정"),
            ]
        )
        timing.append(
            [
                name,
                runlabel,
                stats["current_baselines_generated"],
                stats["current_baseline_aliases"],
                stats["upstream_baselines_reused"],
                stats["actual_generation_calls"],
                e["timings"].get("model_load_and_weight_verification_seconds", "미측정"),
                e["baseline_generation_seconds"],
                e["baseline_median_seconds"],
                e["timings"].get("current_ON_seconds", "미측정"),
                e["timings"].get("total_seconds", "미측정"),
            ]
        )
        for g in e["counts"]:
            rows.append(
                [
                    name,
                    runlabel,
                    g["split"],
                    g["mechanism_family"],
                    g["condition"],
                    g["style"],
                    f"{g['correct']}/{g['cases']}",
                    g["designated_lure"],
                    g["OTHER"],
                    g["invalid"],
                    g["truncated"],
                ]
            )
        for g in e["paired_counts"]:
            pairs.append(
                [
                    name,
                    runlabel,
                    g["split"],
                    g["mechanism_family"],
                    g["style"],
                    g["scenario_pairs"],
                    g["rescues"],
                    g["hurts"],
                ]
            )
        for g in e["interventions"]:
            effects.append(
                [
                    name,
                    runlabel,
                    g["split"],
                    g["mechanism_family"],
                    g["condition"],
                    g["arm"],
                    g["layer"],
                    g["region"],
                    g["candidate_id"],
                    g["alpha"],
                    g["seed"],
                    g["available"],
                    g["unavailable"],
                    g["BF16_noop_generations"],
                    f"{g['before_correct']}/{g['available']}" if g["available"] else "미측정",
                    f"{g['after_correct']}/{g['available']}" if g["available"] else "미측정",
                    f"{g['nonzero_before_correct']}/{g['valid_nonzero_edit_denominator']}"
                    if g["valid_nonzero_edit_denominator"]
                    else "미측정",
                    f"{g['nonzero_after_correct']}/{g['valid_nonzero_edit_denominator']}"
                    if g["valid_nonzero_edit_denominator"]
                    else "미측정",
                    g["repairs"],
                    g["harms"],
                    g["actual_nonzero_edits"],
                ]
            )
        for g in (e.get("lens_quality") or {}).get("layers", []):
            lenses.append(
                [
                    name,
                    runlabel,
                    g["layer"],
                    g["complete_paired_units"],
                    g["jlens_both_correct_pairs"],
                    g["ordinary_both_correct_pairs"],
                    "도구 대조 통과" if g["eligible"] else "기준 미달(원인 증거 아님)",
                ]
            )
    limits = "".join(f"<li>{esc(line)}</li>" for line in data["limits"])
    execution_table = table(["실행", "일정 관리 원문", "과학 검증", "확인 내용"], execution)
    scope_table = table(
        ["모델", "실험", "입력", "시나리오", "규칙", "기존 앵커", "분할", "측정 범위"], scope
    )
    primary_table = table(
        [
            "모델",
            "실험",
            "분할",
            "규칙",
            "조건",
            "표현",
            "정답",
            "함정답",
            "다른 오답",
            "형식 실패",
            "잘림",
        ],
        rows,
    )
    pair_table = table(["모델", "실험", "분할", "규칙", "표현", "쌍", "교정", "손상"], pairs)
    effect_table = table(
        [
            "모델",
            "실험",
            "분할",
            "규칙",
            "조건",
            "개입",
            "층",
            "위치",
            "후보",
            "세기",
            "RD seed",
            "실행",
            "미실행",
            "변경 없음(BF16)",
            "전체 전 정답",
            "전체 후 정답",
            "실제 변경 전 정답",
            "실제 변경 후 정답",
            "교정",
            "손상",
            "실제 변경",
        ],
        effects,
    )
    sampling_table = table(
        [
            "모델",
            "실험",
            "실행 조건",
            "실제 변경",
            "변경 없음",
            "미실행 대조",
            "donor 조건",
            "교정 시나리오/대상",
            "donor 교정 조건",
            "donor 고유 입력",
            "일반문제 조건",
            "손상 일반문제 입력",
        ],
        sampling,
    )
    direction_table = table(["모델", "실험", "탐색 층", "선정 근거와 한계"], directions)
    timing_table = table(
        [
            "모델",
            "실험",
            "새 OFF 호출",
            "별칭",
            "이전 OFF 재사용",
            "총 새 호출",
            "로딩 초",
            "원본 OFF 합계 초",
            "OFF 중앙값 초",
            "새 ON 초",
            "작업 초",
        ],
        timing,
    )
    lens_table = table(
        ["모델", "실험", "층", "쌍(최소8)", "J-Lens 양쪽 정답", "기본 읽기 양쪽 정답", "판정"],
        lenses,
    )
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>함정 특징 후속 실험 · 2026-10-10</title>
<style>body{{font:16px/1.7 system-ui;max-width:1150px;margin:32px auto;padding:0 20px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}
.scroll{{overflow-x:auto}}td{{min-width:60px}}
th{{background:#f3f4f6}}.note{{padding:16px;background:#f3f4f6}}h1,h2{{line-height:1.3}}</style>
<h1>함정에 관여하는 공통 특징 찾기 — 후속 실험</h1><p>{esc(data["status"])}</p>
<p>보고 시각 UTC: {esc(data["generated_at_utc"])}
· 22시 마감 보고: {data["deadline_cutoff_report"]}</p>
<div class="note"><ol>{summary}</ol></div><h2>실행과 파일 검증</h2>
{execution_table}<h2>실제로 측정한 범위</h2>{scope_table}
<h2>별도 CPU 감사 기록</h2><p>현재 원본·아카이브 SHA와 일치하는 기존 감사 기록입니다.
이 보고서는 텐서를 재계산하지 않았고
저장되지 않은 post/head 텐서의 독립 검증을 주장하지 않습니다.</p>
<ul>{"".join(evidence_links)}</ul>
<h2>원문과 대조 표현</h2><p>라운드·데이터 SHA가 다른 실행은 합쳐 성능을 계산하지 않았습니다.</p>
{primary_table}<h2>같은 시나리오에서 표현 교정·손상</h2>
<p>여러 표현의 비교 건수입니다. 다른 규칙의 독립 문제군 수가 아닙니다.</p>{pair_table}
<h2>실제 내부 개입</h2><p>전체 상태를 바꾼 donor와 특징·방향 개입은 별개입니다.
미실행 대조의 효과는 0이 아니라 미확인(None)입니다.
BF16에서 실제 변화가 없는 호출은 유효한 비제로 개입에서 분리했습니다.</p>
<h3>조건 수와 고유 문항 수</h3><p>동일 문항의 층·위치를 바꾼 여러 조건은
독립 문항이 아닙니다. 한 곳이라도 교정된 시나리오 수는 탐색 결과이며,
모든 문항에 공통으로 적용할 정책이 입증됐다는 뜻은 아닙니다.</p>{sampling_table}
<p>ordinary는 함정 규칙이 없는 일반 문제입니다. 해당 행의 손상은
핵심 함정 문제의 교정·전이와 구분해서 읽습니다.</p>{effect_table}
<h3>방향 실험의 층 선정</h3>{direction_table}
<h2>J-Lens 도구 대조</h2><p>독립 개념 대조입니다.
12시나리오 쌍은 6개 계산 템플릿입니다. 읽기값 크기를 원인이나 층의 중요도로 해석하지 않습니다.
읽기 품질 기준 미달은 측정 결과이며, 파일 회수·실행 실패와 다릅니다.</p>
{lens_table}<h2>시간과 실제 호출 수</h2>
<p>GPU 작업 내부 시간입니다. 부팅·설치·대기·파일 회수는 제외했습니다.
이전 단계 출력 재사용은 새 정확도 실험이 아닙니다.</p>{timing_table}
<h2>해석 범위</h2><ul>{limits}</ul></html>"""


def atomic_generated_file(path, data):
    """Atomically replace derived output only, never scientific input artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".report-tmp-", delete=False
        ) as out:
            temporary = Path(out.name)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def derived_report_lock(destination):
    """Serialize simultaneous periodic/final writers; never lock a GPU run."""
    path = destination / ".report-write.lock"
    until = time.monotonic() + 30
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= until:
                fail("Concurrent_derived_report_write_lock_timeout")
            time.sleep(0.05)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(f"pid={os.getpid()} utc={datetime.now(UTC).isoformat()}\n")
        yield
    finally:
        path.unlink(missing_ok=True)


def preserve_existing_report(existing, incoming):
    if (
        existing.get("deadline_cutoff_report") is True
        and incoming.get("deadline_cutoff_report") is not True
    ):
        return True
    observed = existing.get("state_observed_at_utc", existing.get("generated_at_utc"))
    other = incoming.get("state_observed_at_utc", incoming.get("generated_at_utc"))
    if not observed or not other:
        return False
    return datetime.fromisoformat(observed.replace("Z", "+00:00")) > datetime.fromisoformat(
        other.replace("Z", "+00:00")
    )


def save_report(payload, output_root=OUTPUT, *, presentation_root=PRESENTATION):
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    content = render_html(payload)
    primary, pairs, effects, sampling = [], [], [], []
    for e in payload["runs"]:
        if e["FULL_verified"]:
            common = {
                "job_id": e["job_id"],
                "model_id": e["model_id"],
                "round": e["round"],
                "phase": e["phase"],
                "dataset_sha256": e["dataset_sha256"],
            }
            primary += [dict(common, **g) for g in e["counts"]]
            pairs += [dict(common, **g) for g in e["paired_counts"]]
            effects += [dict(common, **g) for g in e["interventions"]]
            sampling.append(dict(common, **e["intervention_sampling"]))
    files = {
        "summary.json": raw.encode("utf-8"),
        "final.html": content.encode("utf-8"),
        "five_line_summary.txt": ("\n".join(payload["five_line_summary"]) + "\n").encode("utf-8"),
    }
    for entry in payload["runs"]:
        for proof in entry.get("recorded_supplemental_cpu_evidence", []):
            data = (ROOT / proof["path"]).read_bytes()
            if sha_bytes(data) != proof["sha256"]:
                fail("Supplemental_CPU_proof_changed_before_copy")
            files[proof["presentation_proof_path"]] = data
    for name, rows in (
        ("primary_counts.csv", primary),
        ("paired_rescue_hurt.csv", pairs),
        ("physical_interventions.csv", effects),
        ("intervention_sampling.csv", sampling),
    ):
        buffer = io.StringIO(newline="")
        fields = list(rows[0]) if rows else ["job_id", "model_id", "dataset_sha256"]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        files[name] = buffer.getvalue().encode("utf-8-sig")
    for destination in (Path(output_root), Path(presentation_root)):
        destination.mkdir(parents=True, exist_ok=True)
        with derived_report_lock(destination):
            existing_path = destination / "summary.json"
            existing = previous.read_json(existing_path) if existing_path.is_file() else {}
            if preserve_existing_report(existing, payload):
                continue
            # summary.json is the last commit marker; each file is individually atomic.
            for name, data in files.items():
                if name != "summary.json":
                    atomic_generated_file(destination / name, data)
            atomic_generated_file(existing_path, files["summary.json"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--audit-run")
    args = parser.parse_args(argv)
    if args.audit_run:
        checked = audit_run(args.audit_run)
        print(
            json.dumps(
                {k: v for k, v in checked.items() if k != "phase_ledgers"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if checked["FULL_verified"] and checked["native_proof_verified"] else 1
    payload = report(args.state)
    if args.save:
        save_report(payload, args.output_root)
    print(
        json.dumps(
            {"status": payload["status"], "five_line_summary": payload["five_line_summary"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

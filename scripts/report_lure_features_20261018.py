"""Fail-closed, CPU-only reporting for the October 18 lure-feature experiment.

Transport, uploaded source, scientific coverage and native BF16 receipts must
all pass before a result enters performance tables. Cohorts, policies, layers,
worlds and actual wrong-answer types are never silently pooled. Historical
October 17 corrections are new derived files, not edits to previous evidence.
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
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import report_jlens_followup_20261010 as legacy  # noqa: E402
from scripts import report_lure_transfer_20261017 as previous  # noqa: E402

OUTPUT = ROOT / "results/analysis/lure_features_20261018"
PRESENTATION = ROOT / "results/analysis/presentation/2026-10-18/lure_features"
JOB = "lure_features_20261018"
PHASES = {"frozen_confirmation", "sae_discovery"}
RUN_NAME = re.compile(
    r"research_20261018_lure_(frozen_confirmation|sae_discovery)_"
    r"(2b|9b|27b|35ba3b)\Z"
)
MODELS = legacy.SIZE_MODEL
REQUIRED = {
    "summary.json",
    "results.json",
    "progress.json",
    "timings.json",
    "native_proof.json",
    "behavior.json",
    "interventions.json",
    "identity_checks.json",
    "captured_states.pt",
    "case_metadata.json",
    "stage_complete.json",
    "candidate_bank_metadata.json",
    "capture_instrumentation.json",
    "candidate_freeze.json",
    "config_snapshot.json",
    "model_manifest.json",
    "region_token_positions.json",
    "candidate_metadata.json",
}
HELPERS = {
    "development_job_source_sha256": "experiments/jobs/jlens_generalization_20261010.py",
    "generation_adapter_sha256": "experiments/jobs/jlens_generalization_v2_20261010.py",
    "legacy_followup_source_sha256": "experiments/jobs/jlens_followup_20261010.py",
    "final_job_source_sha256": "experiments/jobs/jlens_generalization_final_20261010.py",
}


def fail(code):
    raise ValueError(code)


def require(condition, code):
    if not condition:
        fail(code)


def exact(value, expected, code):
    require(type(value) is type(expected) and value == expected, code)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_sha(value):
    return isinstance(value, str) and legacy.previous.SHA.fullmatch(value) is not None


def finite(value):
    return type(value) in {int, float} and math.isfinite(value)


def rows_from(value):
    return value if isinstance(value, list) else value["cases"]


def unique_rows(rows, key, code):
    require(isinstance(rows, list), code)
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), code)
    return result


def verify_full(run):
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
    match = RUN_NAME.fullmatch(config["run"]["name"])
    require(config["run"].get("job") == JOB and match is not None, "Owned_Oct18_job_required")
    phase, size = match.groups()
    exact(config["probe"]["phase"], phase, "Exact_config_phase_required")
    exact(config["model"]["id"], MODELS[size], "Exact_config_model_required")
    receipt, collection, execution = (
        read(run / name)
        for name in ("collection_receipt.json", "collection_status.json", "exec_status.json")
    )
    archive = run / "artifacts.zip"
    require(
        receipt.get("scope") == "full"
        and collection.get("status") == "collected"
        and collection.get("compute_status") == "validated_complete"
        and type(execution.get("returncode")) is int
        and execution["returncode"] == 0
        and execution.get("done_marker_seen") is True
        and execution.get("failure_codes") == []
        and safe_sha(receipt.get("archive_sha256"))
        and legacy.previous.sha_file(archive) == receipt["archive_sha256"]
        and execution.get("archive_sha256") == receipt["archive_sha256"]
        and type(receipt.get("archive_bytes")) is int
        and receipt["archive_bytes"] == archive.stat().st_size
        and receipt.get("not_collected_from_full_manifest", []) == [],
        "Successful_real_DONE_complete_FULL_and_archive_SHA_required",
    )
    manifest = read(run / "artifacts/artifact_manifest.json")
    remote = "/content/mindscopex_artifacts/" + config["run"]["name"]
    require(
        manifest.get("run_name") == config["run"]["name"]
        and manifest.get("job") == JOB
        and type(manifest.get("job_returncode")) is int
        and manifest["job_returncode"] == 0
        and manifest.get("remote_run_dir") == collection.get("remote_run_dir") == remote,
        "Exact_successful_remote_manifest_required",
    )
    expected = unique_rows(manifest["files"], "name", "Unique_FULL_member_names_required")
    values, hashes = {}, {}
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        require(
            len(names) == len(set(names))
            and all(legacy.previous.safe_member(n) for n in names)
            and set(names) == set(expected) | {"artifact_manifest.json"}
            and REQUIRED <= set(names)
            and zipped.testzip() is None,
            "Exact_FULL_inventory_CRC_and_required_outputs_required",
        )
        for name in names:
            local = run / "artifacts" / name
            require(
                not any(p.is_symlink() for p in (local, *local.parents)),
                "Regular_FULL_members_required",
            )
            raw = local.read_bytes()
            require(zipped.read(name) == raw, "Local_bytes_must_equal_FULL_archive")
            hashes[name] = sha_bytes(raw)
            if name != "artifact_manifest.json":
                item = expected[name]
                require(
                    item.get("size") == len(raw) and item.get("sha256") == hashes[name],
                    "Every_FULL_member_SHA_size_required",
                )
            if name.endswith(".json"):
                proof = receipt.get("json_files", {}).get(name, {})
                require(
                    proof.get("sha256") == hashes[name] and proof.get("size") == len(raw),
                    "Every_JSON_collection_receipt_required",
                )
                values[name] = json.loads(raw)
    return config, phase, values, hashes, receipt


def verify_source(run, config, *, root):
    source = run / "source.zip"
    receipt = read(run / "source_upload_receipt.json")
    require(
        receipt.get("status") == "verified_complete_source_upload"
        and receipt.get("source_sha256") == legacy.previous.sha_file(source)
        and receipt.get("source_size_bytes") == source.stat().st_size,
        "Verified_complete_source_upload_required",
    )
    probe, provenance = config["probe"], config["provenance"]
    with zipfile.ZipFile(source) as zipped:
        names = zipped.namelist()
        require(
            len(names) == len(set(names)) and zipped.testzip() is None,
            "Unique_CRC_valid_source_archive_required",
        )

        def member(path):
            require(
                legacy.previous.safe_member(path) and names.count(path) == 1,
                "Unique_safe_source_member_required",
            )
            return zipped.read(path)

        def pinned(path, digest):
            require(safe_sha(digest), "Explicit_source_SHA_required")
            raw = member(path)
            require(sha_bytes(raw) == digest, "Uploaded_source_member_SHA_required")
            return raw

        require(
            member("experiments/configs/" + config["run"]["name"] + ".toml")
            == (run / "config.toml").read_bytes(),
            "Exact_uploaded_execution_config_required",
        )
        job_path = "experiments/jobs/" + JOB + ".py"
        pinned(job_path, provenance["job_source_sha256"])
        require(
            legacy.previous.sha_file(root / job_path) == provenance["job_source_sha256"],
            "Explicitly_frozen_current_worker_source_required",
        )
        for key, path in HELPERS.items():
            pinned(path, provenance[key])
        contract = provenance.get("worker_contract_sources")
        require(
            isinstance(contract, dict) and len(contract) >= 8,
            "Pinned_transitive_worker_contract_sources_required",
        )
        for path, digest in contract.items():
            pinned(path, digest)
        dataset = json.loads(pinned(probe["dataset_path"], probe["dataset_sha256"]))
        from scripts.prepare_lure_features_dataset_20261018 import validate_dataset

        validate_dataset(dataset)
        cases = rows_from(dataset)
        cases = [dict(c, prompt=c["question"] + " Give one number only.\nAnswer:") for c in cases]
        lookup = unique_rows(cases, "case_id", "Unique_uploaded_cases_required")
        require(
            bool(lookup) and {c["split"] for c in cases} == {"DISC", "CONFIRM"},
            "DISC_and_fresh_CONFIRM_only_required",
        )
        require(
            len(cases) == 216
            and Counter(c["split"] for c in cases) == {"DISC": 54, "CONFIRM": 162},
            "Prespecified_216_case_cohort_required",
        )
        model_path = probe["model_manifest_path"]
        model_raw = pinned(
            model_path, provenance.get("model_manifest_sha256", probe.get("model_manifest_sha256"))
        )
        model = json.loads(model_raw)["models"][config["model"]["id"]]
        require(
            config["model"].get("revision") == model["revision"]
            and config["model"].get("dtype") == "bfloat16"
            and config["model"].get("attn_implementation") == "sdpa",
            "Pinned_native_BF16_model_revision_SDPA_required",
        )
        pinned(probe["bank_path"], probe["bank_sha256"])
        bank = json.loads(pinned(probe["bank_manifest_path"], probe["bank_manifest_sha256"]))
        parent = None
        if config["probe"]["phase"] == "sae_discovery":
            parent = json.loads(pinned(probe["parent_result_path"], probe["parent_result_sha256"]))
    return cases, model, bank, parent


def verify_bank_origin(bank, config, values, *, root, _memo=None):
    """Independently bind each frozen vector bank to its collected old source."""
    model_id = config["model"]["id"]
    require(
        bank.get("model_id") == model_id
        and bank.get("model_revision") == config["model"]["revision"]
        and bank.get("bank_sha256") == config["probe"]["bank_sha256"]
        and bank.get("bank_path") == config["probe"]["bank_path"],
        "Frozen_bank_manifest_matches_uploaded_bank_required",
    )
    origin = bank["source_provenance"]
    require(
        origin.get("frozen_before_current_CONFIRM_generation") is True
        and origin.get("model_reexecuted") is False,
        "Prospective_historical_bank_required",
    )
    if _memo is None:
        _memo = {}
    own = previous.audit_run(origin["source_run_dir"], root=root, _memo=_memo)
    reference = previous.audit_run(origin["reference_9B_direction_run"], root=root, _memo=_memo)
    require(
        own.get("verified") is True
        and reference.get("verified") is True
        and own["archive_sha256"] == origin["source_archive_sha256"]
        and reference["archive_sha256"] == origin["reference_9B_direction_archive_sha256"]
        and own["artifact_sha256"]["followup.json"] == origin["source_followup_sha256"]
        and own["artifact_sha256"]["captured_states.pt"] == origin["captured_states_sha256"],
        "Historical_bank_requires_FULL_verified_own_and_reference_sources",
    )
    source = legacy.previous.canonical_run(origin["source_run_dir"], root=root)
    original = read(source / "artifacts/followup.json")
    snapshot = bank["expected_initial_weight_snapshot"]
    require(
        snapshot
        == original["native_proof"]["initial_weight_snapshot"]
        == values["native_proof.json"]["initial_weight_snapshot"],
        "Historical_bank_and_current_whole_weights_must_match",
    )
    before = {r["case_id"]: r for r in own["phase_ledgers"]["behavior"]}
    pairs = unique_rows(origin["source_pairs"], "pair_id", "Unique_historical_fit_pairs_required")
    require(
        len(pairs) >= 2 and len({p["family"] for p in pairs.values()}) >= 2,
        "Two_historical_rules_required",
    )
    for pair in pairs.values():
        require(
            pair["trap"] in before and pair["clean"] in before,
            "Historical_fit_pair_actual_source_rows_required",
        )
        exact(
            pair["own_trap_label"],
            before[pair["trap"]]["answer_label"],
            "Actual_own_model_historical_trap_label_required",
        )
        exact(
            pair["own_clean_label"],
            before[pair["clean"]]["answer_label"],
            "Actual_own_model_historical_clean_label_required",
        )
    directions = unique_rows(bank["directions"], "layer", "Unique_frozen_direction_layers_required")
    exact(
        set(directions),
        set(config["probe"]["direction_layers"]),
        "Frozen_direction_sites_must_match_config",
    )
    hidden = values["native_proof.json"]["initial_weight_snapshot"]["head_shape"][1]
    for direction in directions.values():
        require(
            direction.get("shape", direction.get("direction_shape")) == [hidden]
            and direction.get("dtype") == "torch.float32"
            and safe_sha(direction.get("direction_sha256"))
            and finite(direction.get("direction_l2"))
            and direction["direction_l2"] > 0
            and set(direction["fit_pair_ids"]) == set(pairs)
            and set(direction["families"]) == {p["family"] for p in pairs.values()},
            "Explicit_finite_source_bound_direction_metadata_required",
        )
    freeze = values["candidate_freeze.json"]
    if config["probe"]["phase"] == "frozen_confirmation":
        require(
            freeze.get("bank_sha256") == bank["bank_sha256"]
            and freeze.get("frozen_before_new_confirmation_outputs") is True
            and freeze.get("source_provenance") == origin,
            "Historical_bank_frozen_before_new_outputs_required",
        )
        observed = unique_rows(
            values["candidate_metadata.json"], "layer", "Actual_loaded_direction_metadata_required"
        )
        exact(set(observed), set(directions), "Every_loaded_frozen_direction_required")
        for layer, claimed in directions.items():
            actual = observed[layer]
            require(
                actual.get("direction_sha256") == claimed["direction_sha256"]
                and actual.get("direction_shape")
                == claimed.get("shape", claimed.get("direction_shape"))
                and actual.get("candidate_id") == claimed["candidate_id"]
                and actual.get("fit_scope") == claimed["fit_scope"]
                and actual.get("fit_pair_ids") == claimed["fit_pair_ids"]
                and actual.get("families") == claimed["families"],
                "Actual_loaded_vector_receipts_must_match_uploaded_manifest",
            )
    return {
        "source_archive_sha256": own["archive_sha256"],
        "reference_archive_sha256": reference["archive_sha256"],
        "direction_tensor_independently_recomputed_by_reporter": False,
        "other_model_contrasts_are_not_own_error_verified_features": True,
    }


def verify_native_rows(values, cases, config, model):
    legacy.verify_native(values, model, config)
    ledger, summary = values["results.json"], values["summary.json"]
    phase = config["probe"]["phase"]
    exact(values["config_snapshot.json"], config, "Actual_config_snapshot_required")
    exact(values["model_manifest.json"], model, "Actual_pinned_model_manifest_required")
    exact(values["case_metadata.json"], cases, "Every_prepared_source_case_metadata_required")
    exact(values["progress.json"], summary, "Final_progress_must_equal_complete_summary")
    exact(ledger.get("timings"), values["timings.json"], "Actual_timing_ledger_required")
    for name, content in (
        ("results", ledger),
        ("summary", summary),
        ("progress", values["progress.json"]),
    ):
        require(
            content.get("job") == JOB
            and content.get("phase") == phase
            and content.get("complete") is True
            and content.get("stage") == "complete"
            and content.get("status") == "completed_lure_features"
            and content.get("failure") is None,
            "Complete_exact_job_phase_" + name,
        )
    require(
        ledger.get("source_run_name") == config["run"]["name"]
        and ledger.get("job_source_sha256") == config["provenance"]["job_source_sha256"]
        and ledger.get("model_id") == config["model"]["id"]
        and ledger.get("dataset_sha256") == config["probe"]["dataset_sha256"]
        and ledger.get("FINAL_TEST_opened") is False,
        "Exact_source_bound_results_required",
    )
    lookup = {c["case_id"]: c for c in cases}
    behavior = values["behavior.json"]
    baseline = unique_rows(behavior, "case_id", "Unique_exact_baseline_case_ids_required")
    require(
        set(baseline) == set(lookup) and ledger.get("behavior") == behavior,
        "Every_source_case_baseline_required",
    )
    for cid, row in baseline.items():
        legacy.previous.audit_native_row(row, lookup[cid], config["model"]["id"])
    inventory = ledger["planned_inventory"]
    exact(set(inventory["baseline_case_ids"]), set(lookup), "Exact_planned_baseline_inventory")
    confirm = {c["case_id"] for c in cases if c["split"] == "CONFIRM"}
    planned_confirm = inventory["confirmation_case_ids"]
    require(
        len(planned_confirm) == len(set(planned_confirm)) and set(planned_confirm) <= confirm,
        "Unique_source_CONFIRM_inventory_required",
    )
    if phase == "frozen_confirmation":
        exact(set(planned_confirm), confirm, "All_162_CONFIRM_cases_must_be_evaluated")
    else:
        require(len(planned_confirm) == 81, "Prespecified_81_CONFIRM_SAE_cases_required")
    interventions = values["interventions.json"]
    require(ledger.get("interventions") == interventions, "Exact_intervention_ledger_required")
    by_slot = unique_rows(interventions, "slot_id", "Unique_physical_intervention_slots_required")
    exact(
        set(by_slot),
        set(inventory["physical_intervention_keys"]),
        "Every_planned_physical_intervention_slot_required",
    )
    identities = values["identity_checks.json"]["checks"]
    identity_slots = unique_rows(identities, "slot_id", "Unique_identity_slots_required")
    exact(
        set(identity_slots),
        set(inventory["unconditional_identity_keys"]),
        "Every_planned_identity_slot_required",
    )
    require(not (set(by_slot) & set(identity_slots)), "Identity_is_not_a_causal_intervention")
    for row in identities:
        legacy.verify_edit(row, lookup, config["model"]["id"], baseline, identity=True)
    for row in interventions:
        require(row.get("case_id") in planned_confirm, "Interventions_only_on_frozen_CONFIRM")
        if row.get("status") == "unavailable":
            require(
                row.get("generation_calls") == 0 and bool(row.get("reason")),
                "Unavailable_controls_are_not_zero_effect_generations",
            )
            continue
        require(row.get("status") == "available", "Explicit_physical_availability_required")
        legacy.verify_edit(row, lookup, config["model"]["id"], baseline)
        before = baseline[row["case_id"]]
        exact(
            row.get("repair"),
            before["answer_label"] != "correct" and row["answer_label"] == "correct",
            "Actual_repair_label_required",
        )
        exact(
            row.get("harm"),
            before["answer_label"] == "correct" and row["answer_label"] != "correct",
            "Actual_harm_label_required",
        )
    fixed = {
        (r["case_id"], r["layer"], r["candidate_id"], r["region"]): r
        for r in interventions
        if r["arm"] in {"fixed_candidate", "SAE_suppression"}
    }
    for row in interventions:
        if row["arm"] != "random_direction" or row["status"] == "unavailable":
            continue
        target = fixed.get((row["case_id"], row["layer"], row["candidate_id"], row["region"]))
        require(
            target is not None and target.get("status") == "available",
            "RD_requires_own_available_candidate",
        )
        norm = target["actual_BF16_edit_l2"]
        require(
            norm > 0 and abs(row["actual_BF16_edit_l2"] - norm) / norm <= 0.02,
            "Within_layer_own_physical_BF16_RD_norm_match_required",
        )
    if phase == "frozen_confirmation":
        layers = config["probe"]["direction_layers"]
        seeds = config["probe"]["random_direction_seeds"]
        expected = {
            (cid, layer, arm, seed)
            for cid in planned_confirm
            for layer in layers
            for arm, seed in [
                ("fixed_candidate", 0),
                ("reverse_candidate", 0),
                ("digit1_head_bias", 0),
            ]
            + [("random_direction", seed) for seed in seeds]
        }
        actual = {
            (r["case_id"], r["layer"], r["arm"], r["random_direction_seed"]) for r in interventions
        }
        exact(actual, expected, "Every_case_layer_fixed_reverse_RD3_digit1_required")
        require(len(interventions) == len(expected), "No_duplicate_physical_conditions_required")
        for row in interventions:
            alpha = {
                "fixed_candidate": 0.5,
                "reverse_candidate": -0.5,
                "random_direction": 1.0,
                "digit1_head_bias": 1.0,
            }[row["arm"]]
            exact(row["alpha"], alpha, "Prospectively_fixed_arm_dose_required")
            require(row["region"] == "last_prefill", "Frozen_confirmation_prefill_site_required")
            if row["arm"] == "digit1_head_bias" and row["status"] == "available":
                target = fixed[(row["case_id"], row["layer"], row["candidate_id"], row["region"])]
                norm = target["actual_BF16_edit_l2"]
                require(
                    norm > 0 and abs(row["actual_BF16_edit_l2"] - norm) / norm <= 0.02,
                    "Digit_one_control_requires_own_physical_norm_match",
                )
    else:
        verify_sae_scope(values, cases, config, interventions)
    stage = values["stage_complete.json"]
    require(
        stage.get("complete") is True and stage.get("job") == JOB and stage.get("phase") == phase,
        "Successful_exact_stage_complete_required",
    )
    return behavior, interventions, identities


def verify_artifact_links(values, hashes):
    ledger, stage = values["results.json"], values["stage_complete.json"]
    exact(stage.get("results_sha256"), hashes["results.json"], "Completed_results_SHA_required")
    exact(
        stage.get("native_proof_sha256"),
        hashes["native_proof.json"],
        "Completed_native_proof_SHA_required",
    )
    exact(
        ledger.get("captured_states_sha256"),
        hashes["captured_states.pt"],
        "Captured_BF16_state_archive_SHA_required",
    )
    exact(
        ledger.get("native_proof"),
        values["native_proof.json"],
        "Results_native_proof_must_match_artifact",
    )
    require(not ledger.get("reasoning"), "No_reasoning_generation_in_this_OFF_study")
    exact(
        values["summary.json"].get("planned_inventory"),
        ledger["planned_inventory"],
        "Summary_planned_inventory_must_match_results",
    )
    for key, value in values["summary.json"].items():
        exact(ledger.get(key), value, "Complete_results_and_summary_must_match")
    exact(
        ledger.get("identity_checks"),
        values["identity_checks.json"]["checks"],
        "Actual_identity_ledger_must_match_results",
    )
    exact(
        ledger.get("candidate_metadata"),
        values["candidate_metadata.json"],
        "Actual_candidate_metadata_must_match_results",
    )
    exact(
        values["candidate_bank_metadata.json"],
        values["candidate_metadata.json"],
        "Candidate_metadata_alias_must_match",
    )


def verify_capture_and_calls(values, cases, config):
    ledger, summary, stage = (
        values[k] for k in ("results.json", "summary.json", "stage_complete.json")
    )
    phase = config["probe"]["phase"]
    lookup = {c["case_id"]: c for c in cases}
    baseline = {r["case_id"]: r for r in values["behavior.json"]}
    captures = values["capture_instrumentation.json"]
    exact(
        ledger.get("capture_instrumentation"),
        captures,
        "Actual_recapture_ledger_must_match_results",
    )
    capture_by_id = unique_rows(captures, "case_id", "Unique_prefill_recapture_rows_required")
    expected = set(lookup) if phase == "sae_discovery" else set()
    exact(set(capture_by_id), expected, "Exact_current_instrumentation_call_inventory")
    exact(
        set(ledger["planned_inventory"]["capture_case_ids"]),
        expected,
        "Exact_planned_recapture_case_inventory",
    )
    for cid, row in capture_by_id.items():
        before = baseline[cid]
        policy = dict(before["effective_generation_policy"], max_new_tokens=1)
        require(
            row.get("effective_generation_policy") == policy
            and row.get("generation_calls") == 1
            and row.get("output_tokens") == 1
            and row.get("generated_token_ids") == before["generated_token_ids"][:1]
            and row.get("parent_prefill_exactly_verified") is True,
            "Exactly_one_native_token_for_instrumentation_required",
        )
        for key in ("prompt_token_ids", "first_head_input_sha256", "first_head_logits"):
            exact(row.get(key), before[key], "Recaptured_native_prefill_must_match_parent_head")
    positions = values["region_token_positions.json"]
    exact(set(positions), set(lookup), "Every_case_semantic_token_positions_required")
    layers = config["probe"]["capture_layers"]
    require(
        layers
        and len(layers) == len(set(layers))
        and all(type(layer) is int and layer >= 0 for layer in layers),
        "Unique_prespecified_capture_layers_required",
    )
    exact(ledger.get("captured_layers"), layers, "Actual_capture_layers_must_match_config")
    for cid, regions in positions.items():
        require(
            "last_prefill" in regions and "decisive_premise" in regions,
            "Physical_capture_semantic_positions_required",
        )
        for position in regions.values():
            require(
                type(position) is int and 0 <= position < baseline[cid]["input_tokens"],
                "Semantic_token_positions_must_be_inside_actual_prompt",
            )
        exact(
            regions["last_prefill"],
            baseline[cid]["input_tokens"] - 1,
            "Last_prefill_must_be_the_actual_final_prompt_token",
        )
    generated_baselines = len(baseline) if phase == "frozen_confirmation" else 0
    reused = len(baseline) if phase == "sae_discovery" else 0
    identities = values["identity_checks.json"]["checks"]
    available = sum(r.get("generation_calls", 0) for r in values["interventions.json"])
    calls = generated_baselines + len(captures) + len(identities) + available
    for key, number in (
        ("logical_baseline_rows", len(baseline)),
        ("current_baselines_generated", generated_baselines),
        ("upstream_baselines_reused", reused),
        ("capture_instrumentation_calls", len(captures)),
        ("identity_check_count", len(identities)),
        ("physical_intervention_slots", len(values["interventions.json"])),
        ("actual_generation_calls", calls),
    ):
        exact(summary.get(key), number, "Actual_generation_and_reuse_counts_required")
    exact(stage.get("actual_generation_calls"), calls, "Stage_actual_call_count_required")
    exact(
        values["timings.json"].get("actual_native_generation_calls"),
        calls,
        "Timed_actual_call_count_required",
    )
    exact(
        values["timings.json"].get("independent_repeat_count"),
        0,
        "Recapture_and_identity_are_not_independent_repetitions",
    )


def verify_sae_scope(values, cases, config, interventions):
    metadata, freeze = values["candidate_metadata.json"], values["candidate_freeze.json"]
    require(
        isinstance(metadata, list) and len(metadata) <= 2,
        "At_most_two_prespecified_SAE_features_required",
    )
    source_pairs = {c["pair_id"] for c in cases if c["split"] == "DISC"}
    families = sorted({c["semantic_lineage"] for c in cases if c["split"] == "DISC"})
    targets = {
        c["case_id"]
        for c in cases
        if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
    }
    exact(
        set(values["results.json"]["planned_inventory"]["confirmation_case_ids"]),
        targets,
        "Exact_prospectively_fixed_balanced_SAE_subset_required",
    )
    require(
        freeze.get("frozen_before_confirmation_intervention_generation") is True
        and freeze.get("confirmation_baselines_inherited_not_used_for_selection") is True
        and freeze.get("fit_scope") == "DISC_structural_pairs_not_ON_or_outcome_gated"
        and freeze.get("candidate_count") == len(metadata)
        and freeze.get("candidate_metadata_sha256") == values["_hashes"]["candidate_metadata.json"],
        "Outcome_independent_DISC_candidate_freeze_required",
    )
    by_id = unique_rows(metadata, "candidate_id", "Unique_SAE_candidate_ids_required")
    for candidate in metadata:
        require(
            candidate["layer"] in config["probe"]["sae_layers"]
            and candidate["region"] in {"decisive_premise", "last_prefill"}
            and type(candidate["feature_id"]) is int
            and candidate["feature_id"] >= 0
            and set(candidate["fit_pair_ids"]) == source_pairs
            and candidate["families"] == families,
            "Actual_all_DISC_structural_pairs_and_prespecified_sites_required",
        )
        means = candidate["family_mean_excess"]
        require(
            len(means) == len(families)
            and all(finite(v) for v in means)
            and sum(v > 0 for v in means) == candidate["support_rule_count"] >= 2
            and finite(candidate["score"])
            and candidate["score"] > 0
            and math.isclose(
                sum(means) / len(means), candidate["score"], rel_tol=1e-6, abs_tol=1e-5
            ),
            "Positive_feature_excess_in_two_rules_required",
        )
    expected = {
        (cid, candidate["candidate_id"], arm, seed)
        for cid in targets
        for candidate in metadata
        for arm, seed in [("SAE_suppression", 0), ("SAE_amplification", 0)]
        + [("random_direction", seed) for seed in (19101, 19102, 19103)]
    }
    actual = {
        (r["case_id"], r["candidate_id"], r["arm"], r["random_direction_seed"])
        for r in interventions
    }
    require(
        actual == expected and len(actual) == len(interventions),
        "Every_fixed_SAE_case_feature_arm_seed_required",
    )
    for row in interventions:
        candidate = by_id[row["candidate_id"]]
        require(
            row["layer"] == candidate["layer"] and row["region"] == candidate["region"],
            "Actual_SAE_hook_site_must_match_frozen_candidate",
        )
        if row["arm"] != "random_direction":
            coefficient = row.get("feature_positive_coefficient")
            require(
                row.get("feature_id") == candidate["feature_id"]
                and finite(coefficient)
                and coefficient >= 0
                and type(row.get("feature_in_actual_TopK")) is bool
                and (row["feature_in_actual_TopK"] or coefficient == 0),
                "Actual_nonnegative_signed_TopK_feature_coefficient_required",
            )
            if coefficient == 0:
                exact(
                    row["actual_BF16_edit_l2"],
                    0.0,
                    "Inactive_feature_ablation_must_be_a_realized_noop",
                )
    details = values["results.json"]["phase_details"]
    exact(details.get("candidate_count"), len(metadata), "Actual_SAE_candidate_count_required")
    exact(
        details.get("structural_DISC_pairs"),
        len(source_pairs),
        "Actual_structural_DISC_pairs_required",
    )
    exact(details.get("ON_gated"), False, "SAE_selection_is_not_ON_gated")
    exact(details.get("behavior_outcome_gated"), False, "SAE_selection_is_not_outcome_gated")


def audit_run(run_dir, *, root=ROOT, seen=(), _memo=None):
    """A fresh CPU audit; no model loading, remote calls, or GPU computation."""
    entry = {
        "run_dir": str(run_dir),
        "verified": False,
        "FULL_verified": False,
        "native_proof_verified": False,
        "status": "incomplete_or_unavailable",
    }
    if _memo is None:
        _memo = {}
    try:
        run = legacy.previous.canonical_run(str(run_dir), root=root)
        require(run not in seen, "Parent_source_cycle_forbidden")
        config, phase, values, hashes, receipt = verify_full(run)
        cases, model, bank, parent = verify_source(run, config, root=root)
        values["_hashes"] = hashes
        if parent is not None:
            provenance = config["provenance"]
            source = audit_run(
                provenance["parent_source_run_dir"], root=root, seen=(*seen, run), _memo=_memo
            )
            require(
                source.get("verified") is True
                and source["archive_sha256"] == provenance["parent_source_archive_sha256"],
                "FULL_verified_parent_source_required",
            )
            parent_path = legacy.previous.canonical_run(
                provenance["parent_source_run_dir"], root=root
            )
            original = (parent_path / "artifacts/results.json").read_bytes()
            legacy.verify_frozen_parent_content(
                original, parent, source["artifact_sha256"]["results.json"]
            )
            require(
                parent["dataset_sha256"] == config["probe"]["dataset_sha256"]
                and parent["model_id"] == config["model"]["id"],
                "Same_cohort_model_parent_required",
            )
            exact(
                values["behavior.json"], parent["behavior"], "Exact_reused_parent_OFF_rows_required"
            )
        behavior, interventions, identities = verify_native_rows(values, cases, config, model)
        verify_artifact_links(values, hashes)
        verify_capture_and_calls(values, cases, config)
        bank_source = verify_bank_origin(bank, config, values, root=root, _memo=_memo)
        entry.update(
            verified=True,
            FULL_verified=True,
            native_proof_verified=True,
            status="verified_completed",
            run_name=config["run"]["name"],
            model_id=config["model"]["id"],
            phase=phase,
            dataset_sha256=config["probe"]["dataset_sha256"],
            archive_sha256=receipt["archive_sha256"],
            artifact_sha256=hashes,
            source_sha256=legacy.previous.sha_file(run / "source.zip"),
            source_job_sha256=config["provenance"]["job_source_sha256"],
            frozen_bank_source_verification=bank_source,
            input_count=len(cases),
            identity_count=len(identities),
            execution_counts=values["summary.json"],
            phase_details=values["results.json"].get("phase_details"),
            baseline_counts=baseline_counts(behavior),
            effects=effect_counts(interventions, behavior),
            policy_summary=policy_summary(interventions, behavior),
            paired_world_summary=paired_world_summary(interventions, behavior),
            RD_comparisons=rd_comparisons(interventions, behavior),
            phase_ledgers={"behavior": behavior, "interventions": interventions},
            independent_saved_tensor_recomputation_performed=False,
            raw_result_path=str((run / "artifacts/results.json").relative_to(root)),
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        code = str(exc)
        entry.update(
            status="incomplete_artifacts"
            if isinstance(exc, FileNotFoundError)
            else "verification_failed_or_incomplete",
            error_class=type(exc).__name__,
            error_code=code
            if re.fullmatch(r"[A-Za-z0-9_]{1,160}", code)
            else "validation_failure_details_not_public",
        )
    return entry


def world_id(row):
    return row.get("world_id", row.get("scenario_id", row.get("pair_id", row["case_id"])))


def is_one(row):
    try:
        return Decimal(str(row.get("answer", ""))) == Decimal(1)
    except InvalidOperation:
        return False


def baseline_counts(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[
            (row["split"], row["semantic_lineage"], row["condition"], row["correct_answer"])
        ].append(row)
    return [
        dict(
            split=k[0],
            mechanism_family=k[1],
            condition=k[2],
            answer_digit=k[3],
            cases=len(v),
            worlds=len({world_id(r) for r in v}),
            correct=sum(r["answer_label"] == "correct" for r in v),
            designated_lure=sum(r["answer_label"] == "lure" for r in v),
            OTHER=sum(r["answer_label"] == "other" for r in v),
            output_one=sum(is_one(r) for r in v),
        )
        for k, v in sorted(groups.items())
    ]


def effect_counts(rows, behavior):
    baseline = {r["case_id"]: r for r in behavior}
    groups = defaultdict(list)
    for row in rows:
        before = baseline[row["case_id"]]
        key = (
            row["layer"],
            row["candidate_id"],
            row["alpha"],
            row["arm"],
            row.get("random_direction_seed", 0),
            before["semantic_lineage"],
            before["condition"],
            before["correct_answer"],
            before["answer_label"],
        )
        groups[key].append(row)
    output = []
    for key, selected in sorted(groups.items()):
        available = [r for r in selected if r.get("status") == "available"]
        measured = [r for r in available if r["actual_BF16_edit_l2"] > 0]
        before = [baseline[r["case_id"]] for r in measured]
        output.append(
            dict(
                layer=key[0],
                candidate_id=key[1],
                alpha=key[2],
                arm=key[3],
                seed=key[4],
                mechanism_family=key[5],
                condition=key[6],
                answer_digit=key[7],
                baseline_error=key[8],
                new_rule_relative_to_fit=baseline[selected[0]["case_id"]].get(
                    "new_rule_relative_to_this_fit_dataset", False
                ),
                planned=len(selected),
                available=len(available),
                unavailable=len(selected) - len(available),
                BF16_noop=len(available) - len(measured),
                actual_nonzero=len(measured),
                cases=len({r["case_id"] for r in measured}),
                worlds=len({world_id(r) for r in measured}),
                before_correct=sum(r["answer_label"] == "correct" for r in before),
                after_correct=sum(r["answer_label"] == "correct" for r in measured),
                repairs=sum(r["repair"] for r in measured),
                harms=sum(r["harm"] for r in measured),
                repaired_worlds=len({world_id(r) for r in measured if r["repair"]}),
                harmed_worlds=len({world_id(r) for r in measured if r["harm"]}),
                before_output_one=sum(is_one(r) for r in before),
                after_output_one=sum(is_one(r) for r in measured),
            )
        )
    return output


def rd_comparisons(rows, behavior):
    baseline = {r["case_id"]: r for r in behavior}
    fixed = {
        (r["case_id"], r["layer"], r["candidate_id"], r["region"]): r
        for r in rows
        if r["arm"] in {"fixed_candidate", "SAE_suppression"}
        and r.get("status") == "available"
        and r.get("actual_BF16_edit_l2", 0) > 0
    }
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] != "random_direction" or row.get("status") != "available":
            continue
        key = (row["case_id"], row["layer"], row["candidate_id"], row["region"])
        target = fixed.get(key)
        if target is None or row.get("actual_BF16_edit_l2", 0) <= 0:
            continue
        norm = target["actual_BF16_edit_l2"]
        if abs(row["actual_BF16_edit_l2"] - norm) / norm > 0.02:
            continue
        before = baseline[row["case_id"]]
        groups[
            (
                row["layer"],
                row["candidate_id"],
                target["alpha"],
                row.get("random_direction_seed", 0),
                before["condition"],
                before["correct_answer"],
            )
        ].append((target, row, before))
    return [
        dict(
            layer=k[0],
            candidate_id=k[1],
            alpha=k[2],
            seed=k[3],
            condition=k[4],
            answer_digit=k[5],
            same_case_matched_count=len(v),
            worlds=len({world_id(b) for _, _, b in v}),
            fixed_repairs=sum(a["repair"] for a, _, _ in v),
            fixed_harms=sum(a["harm"] for a, _, _ in v),
            RD_repairs=sum(b["repair"] for _, b, _ in v),
            RD_harms=sum(b["harm"] for _, b, _ in v),
        )
        for k, v in sorted(groups.items())
    ]


def policy_summary(rows, behavior):
    """One policy table, separating new-rule traps, paired truth and ordinary harm."""
    baseline = {r["case_id"]: r for r in behavior}
    groups = defaultdict(list)
    for row in rows:
        groups[
            (row["layer"], row["candidate_id"], row["arm"], row.get("random_direction_seed", 0))
        ].append(row)
    result = []
    for key, selected in sorted(groups.items()):
        measured = [
            r
            for r in selected
            if r.get("status") == "available" and r.get("actual_BF16_edit_l2", 0) > 0
        ]
        for condition in ("trap", "counterfactual", "ordinary"):
            chosen = [r for r in measured if baseline[r["case_id"]]["condition"] == condition]
            new = [
                r
                for r in chosen
                if baseline[r["case_id"]].get("new_rule_relative_to_this_fit_dataset") is True
            ]
            result.append(
                dict(
                    layer=key[0],
                    candidate_id=key[1],
                    arm=key[2],
                    seed=key[3],
                    condition=condition,
                    nonzero_cases=len(chosen),
                    worlds=len({world_id(r) for r in chosen}),
                    before_correct=sum(
                        baseline[r["case_id"]]["answer_label"] == "correct" for r in chosen
                    ),
                    after_correct=sum(r["answer_label"] == "correct" for r in chosen),
                    repairs=sum(r["repair"] for r in chosen),
                    harms=sum(r["harm"] for r in chosen),
                    repaired_worlds=len({world_id(r) for r in chosen if r["repair"]}),
                    harmed_worlds=len({world_id(r) for r in chosen if r["harm"]}),
                    new_rule_cases=len(new),
                    new_rule_repairs=sum(r["repair"] for r in new),
                    new_rule_harms=sum(r["harm"] for r in new),
                    before_output_one=sum(is_one(baseline[r["case_id"]]) for r in chosen),
                    after_output_one=sum(is_one(r) for r in chosen),
                )
            )
    return result


def paired_world_summary(rows, behavior):
    """Require both queries of the same world before counting a paired effect."""
    baseline = {r["case_id"]: r for r in behavior}
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        before = baseline[row["case_id"]]
        if before["condition"] not in {"trap", "counterfactual"}:
            continue
        if row.get("status") != "available" or row.get("actual_BF16_edit_l2", 0) <= 0:
            continue
        key = (row["layer"], row["candidate_id"], row["arm"], row.get("random_direction_seed", 0))
        groups[key][world_id(before)][before["condition"]] = (before, row)
    result = []
    for key, worlds in sorted(groups.items()):
        complete = [value for value in worlds.values() if set(value) == {"trap", "counterfactual"}]
        result.append(
            dict(
                layer=key[0],
                candidate_id=key[1],
                arm=key[2],
                seed=key[3],
                complete_two_query_worlds=len(complete),
                incomplete_nonzero_query_worlds=len(worlds) - len(complete),
                both_queries_correct_before=sum(
                    all(before["answer_label"] == "correct" for before, _ in world.values())
                    for world in complete
                ),
                both_queries_correct_after=sum(
                    all(after["answer_label"] == "correct" for _, after in world.values())
                    for world in complete
                ),
                trap_repair_with_counterfactual_harm=sum(
                    world["trap"][1]["repair"] and world["counterfactual"][1]["harm"]
                    for world in complete
                ),
            )
        )
    return result


def five_lines(entries):
    completed = [e for e in entries if e.get("verified") is True]
    measured = [e for e in completed if any(g["actual_nonzero"] for g in e["effects"])]
    baseline = [e for e in completed if e["phase"] == "frozen_confirmation"]
    counts = "; ".join(
        e["model_id"].split("Qwen3.5-", 1)[-1]
        + " "
        + str(sum(g["correct"] for g in e["baseline_counts"] if g["split"] == "CONFIRM"))
        + "/162"
        for e in baseline
    )
    effects = []
    for e in measured:
        layers = sorted({g["layer"] for g in e["effects"]})
        effects.append(
            e["model_id"].split("Qwen3.5-", 1)[-1]
            + " "
            + e["phase"]
            + " L"
            + ",".join(map(str, layers))
        )
    return [
        f"전체 검증 완료 {len(completed)}/{len(entries)}실행. 미완료는 오답 0개로 세지 않았습니다.",
        "같은 코호트의 CONFIRM 기본 정답: " + (counts or "아직 미확인"),
        "실제로 변경한 실행: "
        + ("; ".join(effects) if effects else "아직 검증된 비제로 개입 없음"),
        "층·후보·정답 숫자·오류 유형별로 집계합니다. 같은 세계의 두 질문은 짝지어 봅니다.",
        "고정·반대 방향, 무작위 대조, 숫자 1 편향과 일반 문제 손상을 함께 확인합니다. "
        "완료 자체가 성능 향상을 뜻하지는 않습니다.",
    ]


def report(state_path=None, *, root=ROOT):
    state = (
        read(state_path or OUTPUT / "state.json")
        if Path(state_path or OUTPUT / "state.json").is_file()
        else {}
    )
    entries, old_source_audit_memo = [], {}
    for job_id, job in state.get("jobs", {}).items():
        entry = (
            audit_run(job["run_dir"], root=root, _memo=old_source_audit_memo)
            if job.get("run_dir")
            else {
                "verified": False,
                "FULL_verified": False,
                "native_proof_verified": False,
                "status": "pending_no_collected_run",
            }
        )
        entry.update(job_id=job_id, scheduler_status=job.get("status"))
        entry.pop("phase_ledgers", None)
        if entry.get("verified"):
            counts = dict(entry["execution_counts"])
            inventory = counts.pop("planned_inventory", {})
            entry["execution_counts"] = counts
            entry["verified_inventory_counts"] = {
                key: len(value) for key, value in inventory.items() if isinstance(value, list)
            }
        entries.append(entry)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "DISC_and_CONFIRM_not_independent_FINAL_TEST",
        "runs": entries,
        "completed_count": sum(e["verified"] for e in entries),
        "status": "verified_completed"
        if entries and all(e["verified"] for e in entries)
        else "partial_failed_or_pending",
        "five_line_summary": five_lines(entries),
        "different_cohorts_or_phases_pooled": False,
        "JLens_guided_causal_feature_proven": False,
    }


def render_html(payload):
    def table(rows):
        if not rows:
            return "<p>미측정</p>"
        columns = list(rows[0])
        return (
            "<table><tr>"
            + "".join("<th>" + html.escape(k) + "</th>" for k in columns)
            + "</tr>"
            + "".join(
                "<tr>"
                + "".join("<td>" + html.escape(str(r.get(k))) + "</td>" for k in columns)
                + "</tr>"
                for r in rows
            )
            + "</table>"
        )

    sections = []
    for entry in payload["runs"]:
        sections.append(
            "<h2>"
            + html.escape(entry["job_id"])
            + "</h2><p>"
            + html.escape(entry["status"])
            + "</p>"
        )
        if entry["verified"]:
            sections.extend(
                [
                    "<h3>기본 출력</h3>",
                    table(entry["baseline_counts"]),
                    "<h3>실제 개입: 층·숫자·오답 유형</h3>",
                    table(entry["effects"]),
                    "<h3>원래 질문과 반대 질문: 같은 세계의 쌍</h3>",
                    table(entry["paired_world_summary"]),
                    "<h3>같은 문항·같은 실제 크기의 무작위 대조</h3>",
                    table(entry["RD_comparisons"]),
                ]
            )
    return (
        "<!doctype html><meta charset='utf-8'><title>함정 특징 검증 · 2026-10-18</title><style>"
        + (
            "body{font:15px/1.6 system-ui;margin:28px}"
            "table{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}"
            "th,td{padding:7px;border:1px solid #ddd;white-space:nowrap}h2{margin-top:36px}</style>"
            "<h1>함정 특징 검증</h1><ol>"
        )
        + "".join("<li>" + html.escape(s) + "</li>" for s in payload["five_line_summary"])
        + "</ol>"
        + "".join(sections)
    )


def save_report(payload, output_root=OUTPUT, *, presentation_root=PRESENTATION):
    files = {
        "summary.json": (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode(),
        "final.html": render_html(payload).encode(),
        "five_line_summary.txt": ("\n".join(payload["five_line_summary"]) + "\n").encode(),
    }
    for field, filename in (
        ("baseline_counts", "baseline_counts.csv"),
        ("effects", "effects.csv"),
        ("RD_comparisons", "RD_comparisons.csv"),
        ("policy_summary", "policy_summary.csv"),
        ("paired_world_summary", "paired_world_summary.csv"),
    ):
        rows = [
            dict(
                job_id=e["job_id"],
                model_id=e["model_id"],
                phase=e["phase"],
                dataset_sha256=e["dataset_sha256"],
                **r,
            )
            for e in payload["runs"]
            if e["verified"]
            for r in e[field]
        ]
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["job_id"])
        writer.writeheader()
        writer.writerows(rows)
        files[filename] = stream.getvalue().encode("utf-8-sig")
    for destination in (Path(output_root), Path(presentation_root)):
        require(
            not destination.resolve().is_relative_to(previous.LEGACY_OUTPUT.resolve())
            and not destination.resolve().is_relative_to(previous.OUTPUT.resolve()),
            "Previous_raw_and_report_directories_are_read_only",
        )
        destination.mkdir(parents=True, exist_ok=True)
        with previous.derived_report_lock(destination):
            for name, raw in files.items():
                if name != "summary.json":
                    legacy.atomic_generated_file(destination / name, raw)
            legacy.atomic_generated_file(destination / "summary.json", files["summary.json"])


def previous_erratum(*, output_root=OUTPUT, presentation_root=PRESENTATION):
    state = read(previous.OUTPUT / "state.json")
    audits = [previous.audit_run(j["run_dir"]) for j in state["jobs"].values() if j.get("run_dir")]
    require(
        len(audits) == 5 and all(a["verified"] for a in audits), "All_five_old_FULL_audits_required"
    )
    direction = next(a for a in audits if a["phase"] == "direction_transfer")
    raw = direction["phase_ledgers"]
    effects = effect_counts(raw["interventions"], raw["behavior"])
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "fresh_FULL_verified_historical_summary_scope_erratum",
        "old_summary_sha256": legacy.previous.sha_file(previous.OUTPUT / "summary.json"),
        "old_outputs_changed": False,
        "all_five_FULL_verified": True,
        "direction_run": direction["run_name"],
        "archive_sha256": direction["archive_sha256"],
        "correction": "r03 기본 출력 비교 때문에 별도 r02 방향 개입이 5줄 요약에서 누락됐습니다.",
        "interpretation": "L31 13/16→16/16. 개선 3표현은 같은 한 세계의 OTHER 오답이며 "
        "정답은 1입니다. RD최대14/16, 일반8/8 유지. 넓은 함정 특징의 증거는 아닙니다.",
        "effects": effects,
        "independent_saved_tensor_recomputation_performed": False,
    }
    for destination in (Path(output_root), Path(presentation_root)):
        destination.mkdir(parents=True, exist_ok=True)
        legacy.atomic_generated_file(
            destination / "previous_20261017_erratum.json",
            (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode(),
        )
        legacy.atomic_generated_file(
            destination / "previous_20261017_erratum.html",
            (
                "<!doctype html><meta charset='utf-8'><h1>10/17 요약 정정</h1><p>"
                + html.escape(result["correction"])
                + "</p><p>"
                + html.escape(result["interpretation"])
                + "</p>"
            ).encode(),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=OUTPUT / "state.json")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--audit-run")
    parser.add_argument("--previous-erratum", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_run:
        checked = audit_run(args.audit_run)
        checked.pop("phase_ledgers", None)
        print(json.dumps(checked, ensure_ascii=False, indent=2))
        return 0 if checked["verified"] else 1
    if args.previous_erratum:
        result = previous_erratum(output_root=args.output_root)
        print(json.dumps({"status": result["status"], "old_outputs_changed": False}))
        return 0
    payload = report(args.state)
    if args.save:
        save_report(payload, args.output_root)
    print(
        json.dumps(
            {"status": payload["status"], "five_line_summary": payload["five_line_summary"]},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

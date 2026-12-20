"""Strict CPU audits and a concise, automatically refreshed research dashboard.

The collected FULL archive, actual uploaded source and native BF16 receipts are
audited by a private instance of the frozen Oct18 auditor. New DISC causal
screening and frozen-policy confirmation are explicit protocol extensions;
historical experiment sources and reports are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib.util
import inspect
import io
import json
import re
import sys
import tomllib
import zipfile
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "results/analysis/feature_iteration_campaign"
JOB = "lure_feature_iteration_v1"
PHASES = {"causal_sae_discovery", "sae_confirmation"}
RUN_NAME = re.compile(
    r"research_20261018_iter_c(?:[0-9]{2})_"
    r"(causal_sae_discovery|sae_confirmation)_(2b|9b|27b|35ba3b)\Z"
)
FROZEN = ROOT / "scripts/report_lure_features_20261018.py"
FROZEN_SHA256 = "19a65b5cd4fdd3ed843a9e8cd4ef436f924060d51ff82153e3a70b9a45f79c20"
PROTOCOL_NOTE = (
    "v1strict_lure: 자동 발견 후보는 지정 함정답 교정만으로 "
    "3세계·2새규칙·3정답 숫자를 충족해야 합니다. "
    "기타 유효오답의 교정은 별도로 보고하며 함정 특징 발견으로 판정하지 않습니다. "
    "잘린 출력·형식 오류의 교정은 별도로 남기고 판정 이득에서 제외합니다. "
    "원래 DISC 후보 선정 결과는 바꾸지 않습니다."
)
LIMITATION_NOTE = (
    "공개 SAE 일부는 Base→후학습 모델 전이이므로 미발견을 특징 부재로 해석하지 않습니다. "
    "일반화는 우선 같은 모델의 새 문항·다른 유형에서 확인합니다. "
    "모델 간 SAE 번호는 직접 대응하지 않습니다."
)


def load_private_engine():
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != FROZEN_SHA256:
        raise ValueError("Frozen_Oct18_auditor_source_changed")
    spec = importlib.util.spec_from_file_location("_iteration_private_Oct18_auditor", FROZEN)
    if spec is None or spec.loader is None:
        raise ImportError("Private_auditor_loader_unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.JOB, module.PHASES, module.RUN_NAME = JOB, PHASES, RUN_NAME
    module.REQUIRED = module.REQUIRED | {
        "selected_policy.json",
        "DISC_candidate_screening.json",
        "historical_weight_binding.json",
    }
    return module


engine = load_private_engine()
read, require, exact = engine.read, engine.require, engine.exact
_original_bank_origin = engine.verify_bank_origin
_original_capture_calls = engine.verify_capture_and_calls


def compile_private_adapter(function, old, new):
    """Mechanically adapt an audited function inside its isolated namespace."""
    text = inspect.getsource(function)
    require(text.count(old) == 1, "Exact_private_auditor_adaptation_point_required")
    exec(compile(text.replace(old, new), str(FROZEN), "exec"), engine.__dict__)
    return engine.__dict__[function.__name__]


_adapted_source = compile_private_adapter(
    engine.verify_source,
    "from scripts.prepare_lure_features_dataset_20261018 import validate_dataset",
    "from scripts.prepare_feature_iteration_dataset import validate_cycle as validate_dataset",
)
_adapted_native = compile_private_adapter(
    engine.verify_native_rows,
    'row.get("case_id") in planned_confirm',
    '(row.get("case_id") in planned_confirm or '
    '(phase == "causal_sae_discovery" and row.get("arm") == "DISC_SAE_suppression" '
    'and lookup[row["case_id"]]["split"] == "DISC"))',
)


def source_policy(run, config):
    if config["probe"]["phase"] != "sae_confirmation":
        return None
    path, digest = (config["probe"][key] for key in ("fixed_policy_path", "fixed_policy_sha256"))
    require(
        engine.legacy.previous.safe_member(path) and engine.safe_sha(digest),
        "Safe_pinned_fixed_policy_source_required",
    )
    with zipfile.ZipFile(run / "source.zip") as zipped:
        require(zipped.namelist().count(path) == 1, "Unique_uploaded_fixed_policy_required")
        raw = zipped.read(path)
    exact(engine.sha_bytes(raw), digest, "Actual_uploaded_fixed_policy_SHA_required")
    return json.loads(raw)


def verify_source(run, config, *, root):
    cases, model, bank, parent = _adapted_source(run, config, root=root)
    require(parent is None, "Both_campaign_phases_require_fresh_OFF_not_parent_replay")
    index = int(re.search(r"_c([0-9]{2})_", config["run"]["name"])[1])
    exact(config["probe"].get("cycle_index"), index, "Config_cycle_index_must_match_owned_run_name")
    require(
        all(c.get("curriculum", {}).get("cycle_index") == index for c in cases),
        "Every_uploaded_case_must_match_requested_cycle",
    )
    builder = "scripts/prepare_feature_iteration_dataset.py"
    with zipfile.ZipFile(run / "source.zip") as zipped:
        require(
            zipped.namelist().count(builder) == 1, "Uploaded_iteration_dataset_validator_required"
        )
        digest = engine.sha_bytes(zipped.read(builder))
    require(
        digest
        == config["provenance"].get("iteration_dataset_builder_sha256")
        == engine.legacy.previous.sha_file(root / builder),
        "Frozen_uploaded_and_current_cycle_validator_SHA_required",
    )
    fixed = source_policy(run, config)
    if fixed is not None:
        require(
            isinstance(fixed.get("policy_id"), str) and bool(fixed["policy_id"]),
            "A_stable_frozen_policy_identifier_is_required",
        )
        require(
            all(
                fixed["policy_id"] in str(c["curriculum"].get("bound_policy_id", "")).split("+")
                for c in cases
            ),
            "Current_model_policy_must_be_in_shared_cohort_binding",
        )
    bank["_fixed_policy"] = fixed
    return cases, model, bank, None


def verify_capture_and_calls(values, cases, config):
    # Both phases generate all 216 native OFF answers once. The frozen helper's
    # fresh-OFF branch is reused without changing any actual source metadata.
    facade = dict(config, probe=dict(config["probe"], phase="frozen_confirmation"))
    _original_capture_calls(values, cases, facade)


def candidate_score(candidate, rows, baseline):
    repairs = sum(r["repair"] for r in rows)
    harms = sum(r["harm"] for r in rows)
    traps = [r for r in rows if r["condition"] == "trap"]
    trap_repairs = sum(r["repair"] for r in traps)
    clean_harms = sum(r["harm"] for r in rows if r["condition"] == "clean")
    lure = sum(r["repair"] and baseline[r["case_id"]]["answer_label"] == "lure" for r in traps)
    return {
        "candidate_id": candidate["candidate_id"],
        "layer": candidate["layer"],
        "feature_id": candidate["feature_id"],
        "contrast_score": candidate["score"],
        "DISC_cases": len(rows),
        "DISC_repairs": repairs,
        "DISC_harms": harms,
        "DISC_net_gain": repairs - harms,
        "DISC_trap_repairs": trap_repairs,
        "DISC_designated_lure_repairs": lure,
        "DISC_OTHER_repairs": trap_repairs - lure,
        "DISC_clean_harms": clean_harms,
        "eligible": trap_repairs >= 1 and repairs > harms and clean_harms == 0,
    }


def verify_sae_scope(values, cases, config, interventions):
    phase = config["probe"]["phase"]
    ledger, metadata = values["results.json"], values["candidate_metadata.json"]
    by_id = engine.unique_rows(metadata, "candidate_id", "Unique_iteration_candidate_ids_required")
    require(len(metadata) <= 6, "At_most_six_DISC_screened_candidates_required")
    baseline = {r["case_id"]: r for r in values["behavior.json"]}
    source = {c["case_id"]: c for c in cases}
    disc = {c["case_id"] for c in cases if c["split"] == "DISC"}
    confirm = {
        c["case_id"]
        for c in cases
        if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
    }
    inventory = ledger["planned_inventory"]
    exact(set(inventory["DISC_screen_case_ids"]), disc, "All_54_DISC_screen_case_ids_required")
    exact(set(inventory["confirmation_case_ids"]), confirm, "Fixed_81_CONFIRM_subset_required")
    screen = [r for r in interventions if r["arm"] == "DISC_SAE_suppression"]
    remaining = [r for r in interventions if r["arm"] != "DISC_SAE_suppression"]
    exact(
        set(inventory["candidate_screening_keys"]),
        {r["slot_id"] for r in screen},
        "Exact_DISC_finite_ablation_slot_inventory_required",
    )
    selected = [c for c in metadata if c.get("selected") is True]
    require(len(selected) <= 1, "Only_one_DISC_frozen_policy_may_enter_CONFIRM")
    policy = values["selected_policy.json"]
    require(
        policy.get("model_id") == config["model"]["id"]
        and policy.get("model_revision") == config["model"]["revision"]
        and policy.get("source_provenance", {}).get("confirmation_outputs_used_for_selection")
        is False,
        "Exact_same_model_DISC_frozen_policy_header_required",
    )
    exact(policy.get("candidates"), selected, "Actual_frozen_selected_policy_required")
    exact(ledger.get("selected_policy"), policy, "Results_selected_policy_must_match_artifact")
    exact(
        ledger.get("DISC_candidate_screening"),
        values["DISC_candidate_screening.json"],
        "Actual_DISC_screening_ledger_required",
    )
    if phase == "causal_sae_discovery":
        expected_screen = {
            (cid, candidate["candidate_id"]) for cid in disc for candidate in metadata
        }
        require(
            {(r["case_id"], r["candidate_id"]) for r in screen} == expected_screen
            and len(screen) == len(expected_screen),
            "Every_DISC_case_candidate_ablation_required",
        )
        scores = []
        families = sorted({source[cid]["semantic_lineage"] for cid in disc})
        pairs = {source[cid]["pair_id"] for cid in disc}
        for candidate in metadata:
            require(
                candidate["region"] == "last_prefill"
                and candidate["layer"] in config["probe"]["sae_layers"]
                and set(candidate["fit_pair_ids"]) == pairs
                and candidate["families"] == families,
                "DISC_only_post_question_candidate_selection_required",
            )
            means = candidate["family_mean_excess"]
            require(
                len(means) == len(families)
                and all(engine.finite(v) for v in means)
                and sum(v > 0 for v in means) == candidate["support_rule_count"] >= 2,
                "Positive_DISC_contrast_support_in_two_rules_required",
            )
            measured = [r for r in screen if r["candidate_id"] == candidate["candidate_id"]]
            require(
                all(r["status"] == "available" for r in measured),
                "DISC_selection_requires_actual_generated_ablations",
            )
            scores.append(candidate_score(candidate, measured, baseline))
        exact(
            values["DISC_candidate_screening.json"],
            scores,
            "Recomputed_DISC_causal_scores_required",
        )
        allowed = [c for c in scores if c["eligible"]]
        ranked = sorted(
            allowed,
            key=lambda c: (
                -c["DISC_net_gain"],
                c["DISC_harms"],
                -c["contrast_score"],
                c["candidate_id"],
            ),
        )
        expected_id = ranked[0]["candidate_id"] if ranked else None
        exact(
            selected[0]["candidate_id"] if selected else None,
            expected_id,
            "Policy_must_be_selected_only_from_actual_DISC_effects",
        )
    else:
        require(
            not screen and not values["DISC_candidate_screening.json"] and len(metadata) == 1,
            "Frozen_confirmation_must_not_refit_or_rescreen_DISC",
        )
    arms = [("SAE_suppression", 0), ("SAE_amplification", 0), ("random_SAE_feature", 0)] + [
        ("random_direction", seed) for seed in (19101, 19102, 19103)
    ]
    expected_confirm = {
        (cid, c["candidate_id"], arm, seed)
        for cid in confirm
        for c in selected
        for arm, seed in arms
    }
    actual = {
        (r["case_id"], r["candidate_id"], r["arm"], r["random_direction_seed"]) for r in remaining
    }
    require(
        actual == expected_confirm and len(actual) == len(remaining),
        "Every_selected_CONFIRM_case_and_six_control_arms_required",
    )
    fixed = {
        (r["case_id"], r["candidate_id"]): r for r in remaining if r["arm"] == "SAE_suppression"
    }
    for row in interventions:
        candidate = by_id[row["candidate_id"]]
        require(
            row["layer"] == candidate["layer"] and row["region"] == "last_prefill",
            "Actual_hook_must_match_frozen_feature_site",
        )
        if row["arm"] in {"DISC_SAE_suppression", "SAE_suppression", "SAE_amplification"}:
            coefficient = row.get("feature_positive_coefficient")
            require(
                row.get("feature_id") == candidate["feature_id"]
                and engine.finite(coefficient)
                and coefficient >= 0
                and type(row.get("feature_in_actual_TopK")) is bool
                and (row["feature_in_actual_TopK"] or coefficient == 0),
                "Actual_signed_positive_TopK_feature_required",
            )
            expected_alpha = -1.0 if row["arm"] == "SAE_amplification" else 1.0
            exact(
                row["alpha"],
                expected_alpha,
                "Prespecified_suppression_and_amplification_dose_required",
            )
        if row["arm"] == "random_SAE_feature":
            require(
                row.get("control_feature_id") == candidate.get("control_feature_id")
                and row.get("control_frequency_receipt")
                == candidate.get("control_frequency_receipt"),
                "Frozen_DISC_frequency_matched_control_required",
            )
            if row["status"] == "available":
                target = fixed[(row["case_id"], row["candidate_id"])]
                norm = target["actual_BF16_edit_l2"]
                require(
                    norm > 0
                    and row.get("control_feature_positive_coefficient", 0) > 0
                    and abs(row["actual_BF16_edit_l2"] - norm) / norm <= 0.02,
                    "Actual_active_SAE_control_requires_own_BF16_norm_match",
                )
    freeze = values["candidate_freeze.json"]
    hashes = values["_hashes"]
    require(
        freeze.get("selected_policy_sha256") == hashes["selected_policy.json"]
        and freeze.get("candidate_metadata_sha256") == hashes["candidate_metadata.json"]
        and freeze.get("DISC_screening_sha256") == hashes["DISC_candidate_screening.json"]
        and freeze.get("confirmation_outputs_used_for_selection") is False
        and freeze.get("frozen_before_confirmation_intervention_generation") is True
        and freeze.get("selected_candidate_count") == len(selected),
        "Source_bound_DISC_only_policy_freeze_required",
    )


def verify_bank_origin(bank, config, values, *, root, _memo=None):
    proof = _original_bank_origin(bank, config, values, root=root, _memo=_memo)
    binding = values["historical_weight_binding.json"]
    require(
        binding.get("bank_sha256") == config["probe"]["bank_sha256"]
        and binding.get("historical_bank_not_used_as_intervention") is True
        and binding.get("source_provenance") == bank["source_provenance"],
        "Historical_bank_only_binds_native_weights_not_intervention",
    )
    proof["historical_directions_used_as_interventions"] = False
    return proof


engine.verify_source = verify_source
engine.verify_sae_scope = verify_sae_scope
engine.verify_capture_and_calls = verify_capture_and_calls
engine.verify_bank_origin = verify_bank_origin


def audit_run(run_dir, *, root=ROOT, seen=(), _memo=None):
    checked = engine.audit_run(run_dir, root=root, seen=seen, _memo=_memo)
    if not checked["verified"]:
        return checked
    try:
        run = engine.legacy.previous.canonical_run(str(run_dir), root=root)
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
        checked["cycle_index"] = int(re.search(r"_c([0-9]{2})_", config["run"]["name"])[1])
        metadata = read(run / "artifacts/candidate_metadata.json")
        checked["candidate_metadata"] = metadata
        checked["selected_policy"] = read(run / "artifacts/selected_policy.json")
        checked["DISC_candidate_screening"] = read(run / "artifacts/DISC_candidate_screening.json")
        for name in (
            "candidate_metadata.json",
            "selected_policy.json",
            "DISC_candidate_screening.json",
        ):
            exact(
                engine.legacy.previous.sha_file(run / "artifacts" / name),
                checked["artifact_sha256"][name],
                "Audited_policy_artifact_must_not_change_before_aggregation",
            )
        checked["model_revision"] = config["model"]["revision"]
        checked["run_dir"] = str(run.relative_to(root))
        checked["baseline_opportunities"] = baseline_opportunities(
            checked["phase_ledgers"]["behavior"], checked["selected_policy"]["candidates"]
        )
        trap_baseline = [
            r
            for r in checked["phase_ledgers"]["behavior"]
            if r["split"] == "CONFIRM" and r["condition"] == "trap"
        ]
        checked["CONFIRM_trap_baseline_validity"] = {
            "cases": len(trap_baseline),
            "valid_correct": sum(
                r.get("valid_complete_answer") is True and r["answer_label"] == "correct"
                for r in trap_baseline
            ),
            "valid_lure": sum(
                valid_wrong(r) and r["answer_label"] == "lure" for r in trap_baseline
            ),
            "valid_OTHER": sum(
                valid_wrong(r) and r["answer_label"] == "other" for r in trap_baseline
            ),
            "format_or_truncation": sum(
                r.get("valid_complete_answer") is not True for r in trap_baseline
            ),
        }
        fixed = source_policy(run, config)
        checked["fixed_policy"] = fixed
        if fixed is not None:
            origin = fixed["source_provenance"]
            source = engine.legacy.previous.canonical_run(origin["source_run_dir"], root=root)
            require(source not in (*seen, run), "Frozen_policy_source_cycle_forbidden")
            previous_audit = audit_run(source, root=root, seen=(*seen, run), _memo=_memo)
            require(
                previous_audit.get("verified") is True
                and previous_audit["archive_sha256"] == origin["source_archive_sha256"]
                and previous_audit["artifact_sha256"]["results.json"] == origin["results_sha256"]
                and previous_audit["source_job_sha256"] == origin["job_source_sha256"],
                "Fixed_policy_requires_independent_FULL_verified_source",
            )
            require(
                fixed["model_id"] == checked["model_id"]
                and fixed["model_revision"] == checked["model_revision"]
                and fixed["candidates"] == checked["selected_policy"]["candidates"]
                and fixed["candidates"] == previous_audit["selected_policy"]["candidates"],
                "Frozen_feature_checkpoint_control_and_site_must_not_refit",
            )
            require(
                checked["dataset_sha256"] != previous_audit["dataset_sha256"],
                "Confirmation_requires_a_fresh_dataset_not_replay",
            )
            current = checked["phase_ledgers"]["behavior"]
            former = previous_audit["phase_ledgers"]["behavior"]
            require(
                not ({r["question"] for r in current} & {r["question"] for r in former}),
                "Fresh_confirmation_questions_must_not_replay_source_questions",
            )
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        code = str(exc)
        checked.update(
            verified=False,
            FULL_verified=False,
            native_proof_verified=False,
            status="verification_failed_or_incomplete",
            error_code=code
            if re.fullmatch(r"[A-Za-z0-9_]{1,160}", code)
            else "fixed_policy_validation_failed",
        )
    return checked


def baseline_opportunities(behavior, candidates):
    fitted = (
        set(candidates[0]["families"])
        if candidates
        else {r["semantic_lineage"] for r in behavior if r["split"] == "DISC"}
    )
    wrong = [
        r
        for r in behavior
        if r["split"] == "CONFIRM"
        and r["condition"] == "trap"
        and valid_wrong(r)
        and r["semantic_lineage"] not in fitted
        and r.get("new_rule_relative_to_this_fit_dataset") is True
    ]
    worlds = {engine.world_id(r) for r in wrong}
    rules = {r["semantic_lineage"] for r in wrong}
    labels = {r["correct_answer"] for r in wrong}
    lure = [r for r in wrong if r["answer_label"] == "lure"]
    lure_worlds = {engine.world_id(r) for r in lure}
    lure_rules = {r["semantic_lineage"] for r in lure}
    lure_labels = {r["correct_answer"] for r in lure}
    return {
        "new_rule_trap_errors": len(wrong),
        "error_worlds": len(worlds),
        "error_rules": sorted(rules),
        "error_gold_labels": sorted(labels),
        "designated_lure_errors": len(lure),
        "designated_lure_error_worlds": len(lure_worlds),
        "designated_lure_error_rules": sorted(lure_rules),
        "designated_lure_error_gold_labels": sorted(lure_labels),
        "sufficient_for_prespecified_gate": len(lure_worlds) >= 3
        and len(lure_rules) >= 2
        and len(lure_labels) >= 3,
    }


def valid_wrong(row):
    return row.get("valid_complete_answer") is True and row.get("answer_label") in {"lure", "other"}


def gate_policy(entry):
    if not entry.get("verified"):
        return None
    candidates = entry["selected_policy"]["candidates"]
    if not candidates:
        return None
    candidate = candidates[0]
    baseline = {r["case_id"]: r for r in entry["phase_ledgers"]["behavior"]}
    rows = [
        r
        for r in entry["phase_ledgers"]["interventions"]
        if r["candidate_id"] == candidate["candidate_id"] and r["split"] == "CONFIRM"
    ]
    fixed = [r for r in rows if r["arm"] == "SAE_suppression" and r["status"] == "available"]
    by_key = {(r["case_id"], r["arm"], r["random_direction_seed"]): r for r in rows}
    matched = []
    for row in fixed:
        norm = row["actual_BF16_edit_l2"]
        if norm <= 0:
            continue
        controls = [
            by_key.get((row["case_id"], "random_direction", seed)) for seed in (19101, 19102, 19103)
        ] + [by_key.get((row["case_id"], "random_SAE_feature", 0))]
        if all(
            r is not None
            and r.get("status") == "available"
            and r.get("actual_BF16_edit_l2", 0) > 0
            and abs(r["actual_BF16_edit_l2"] - norm) / norm <= 0.02
            for r in controls
        ):
            matched.append(row)

    def discovery_net(row):
        return int(row["repair"] and valid_wrong(baseline[row["case_id"]])) - int(row["harm"])

    repaired = [
        r
        for r in matched
        if r["repair"] and r["condition"] == "trap" and valid_wrong(baseline[r["case_id"]])
    ]
    fit_families = set(candidate.get("families", []))
    new_repairs = [
        r
        for r in repaired
        if r["semantic_lineage"] not in fit_families
        and r.get("new_rule_relative_to_this_fit_dataset") is True
    ]
    matched_net = sum(discovery_net(r) for r in matched)
    rd_nets = [
        sum(discovery_net(by_key[(r["case_id"], "random_direction", seed)]) for r in matched)
        for seed in (19101, 19102, 19103)
    ]
    sham_net = sum(discovery_net(by_key[(r["case_id"], "random_SAE_feature", 0)]) for r in matched)
    ordinary_harms = sum(r["harm"] for r in fixed if r["condition"] == "ordinary")
    cf_harms = sum(r["harm"] for r in fixed if r["condition"] == "counterfactual")
    worlds = {engine.world_id(r) for r in new_repairs}
    rules = {r["semantic_lineage"] for r in new_repairs}
    golds = {r["correct_answer"] for r in new_repairs}
    lure_new = [r for r in new_repairs if baseline[r["case_id"]]["answer_label"] == "lure"]
    lure_worlds = {engine.world_id(r) for r in lure_new}
    lure_rules = {r["semantic_lineage"] for r in lure_new}
    lure_golds = {r["correct_answer"] for r in lure_new}
    opportunities = sum(
        valid_wrong(baseline[r["case_id"]]) for r in fixed if r["condition"] == "trap"
    )
    net = sum(discovery_net(r) for r in fixed)
    valid_repairs = [r for r in fixed if r["repair"] and valid_wrong(baseline[r["case_id"]])]
    lure_repairs = sum(baseline[r["case_id"]]["answer_label"] == "lure" for r in valid_repairs)
    eligible = (
        len(lure_worlds) >= 3
        and len(lure_rules) >= 2
        and len(lure_golds) >= 3
        and net > 0
        and matched_net > max(rd_nets, default=0)
        and matched_net > sham_net
        and ordinary_harms == cf_harms == 0
    )
    return {
        "model_id": entry["model_id"],
        "candidate_id": candidate["candidate_id"],
        "eligible": eligible,
        "gate_version": "v1strict_lure",
        "operational_gate_not_universal_proof": True,
        "trap_error_opportunities": opportunities,
        "actual_nonzero_suppression_cases": sum(r["actual_BF16_edit_l2"] > 0 for r in fixed),
        "repairs": len(valid_repairs),
        "designated_lure_repairs": lure_repairs,
        "OTHER_valid_repairs": len(valid_repairs) - lure_repairs,
        "effect_scope": "designated_lure_repair" if lure_repairs else "generic_valid_error_only",
        "designated_lure_specific_gate": eligible,
        "designated_lure_repaired_worlds": len(lure_worlds),
        "designated_lure_improved_new_rules": sorted(lure_rules),
        "designated_lure_repaired_gold_labels": sorted(lure_golds),
        "format_only_repairs_excluded": sum(
            r["repair"] and not valid_wrong(baseline[r["case_id"]]) for r in fixed
        ),
        "harms": sum(r["harm"] for r in fixed),
        "net_correct_gain": net,
        "raw_net_correct_gain": sum(r["repair"] - r["harm"] for r in fixed),
        "matched_control_cases": len(matched),
        "matched_net_gain": matched_net,
        "best_RD_samecase_net_gain": max(rd_nets, default=0),
        "matched_SAE_control_net_gain": sham_net,
        "new_rule_repaired_worlds": len(worlds),
        "improved_new_rules": sorted(rules),
        "repaired_gold_labels": sorted(golds),
        "ordinary_harms": ordinary_harms,
        "counterfactual_harms": cf_harms,
        "matched_control_coverage_sufficient_for_claimed_repairs": bool(matched),
    }


def select_frozen_policy(summary):
    policies = []
    for entry in summary.get("runs", []):
        gate = entry.get("policy_gate")
        if not entry.get("verified") or not gate or not gate["eligible"]:
            continue
        if entry.get("fixed_policy") is not None:
            policies.append(entry["fixed_policy"])
            continue
        policy = {
            "model_id": entry["model_id"],
            "model_revision": entry["model_revision"],
            "candidates": entry["selected_policy"]["candidates"],
            "source_provenance": {
                "source_run_dir": entry["run_dir"],
                "source_archive_sha256": entry["archive_sha256"],
                "results_sha256": entry["artifact_sha256"]["results.json"],
                "job_source_sha256": entry["source_job_sha256"],
            },
        }
        policy["policy_id"] = hashlib.sha256(
            json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:20]
        policies.append(policy)
    return policies


def confirmation_gate(summary, policy):
    return any(
        e.get("verified") is True
        and e.get("phase") == "sae_confirmation"
        and e.get("fixed_policy", {}).get("policy_id") == policy.get("policy_id")
        and e.get("model_id") == policy.get("model_id")
        and e.get("policy_gate", {}).get("eligible") is True
        for e in summary.get("runs", [])
    )


def three_lines(summary):
    complete = [e for e in summary.get("runs", []) if e.get("verified")]
    baselines = []
    for e in complete:
        counts = [
            r for r in e["baseline_counts"] if r["split"] == "CONFIRM" and r["condition"] == "trap"
        ]
        total, correct = sum(r["cases"] for r in counts), sum(r["correct"] for r in counts)
        valid_errors = sum(r.get("designated_lure", 0) + r.get("OTHER", 0) for r in counts)
        validity = e.get("CONFIRM_trap_baseline_validity")
        if validity is not None:
            total, correct = validity["cases"], validity["valid_correct"]
            valid_errors = validity["valid_lure"] + validity["valid_OTHER"]
        baselines.append(
            f"{e['model_id'].split('Qwen3.5-')[-1]} {correct}/{total}(유효오답 {valid_errors})"
        )
    gates = [e["policy_gate"] for e in complete if e.get("policy_gate")]
    effects = "; ".join(
        f"{g['model_id'].split('Qwen3.5-')[-1]} 실제변경 {g['actual_nonzero_suppression_cases']}"
        f"·교정 {g['repairs']}(함정 {g['designated_lure_repairs']}·기타 {g['OTHER_valid_repairs']})"
        f"·손상 {g['harms']}"
        f"·순개선 {g['matched_net_gain']}(무작위 {g['best_RD_samecase_net_gain']}"
        f"·다른특징 {g['matched_SAE_control_net_gain']})"
        for g in gates
    )
    decision = summary.get("decision", "PENDING")
    next_step = {
        "PENDING": "실행·파일 검증 중",
        "CONFIRM_FROZEN_POLICY": "같은 정책을 새 배치에서 재검증",
        "NEEDS_HARDER_DATA": "실제 오답이 나는 새 규칙·조건으로 데이터 보강",
        "NEEDS_CAUSAL_METHOD_CHANGE": "후보 선정·SAE층 조합·자료 복잡도를 보완",
        "EXECUTION_OR_VERIFICATION_INCOMPLETE": "실패·미회수 원인을 분리해 확인",
    }.get(decision, decision)
    if any(g["eligible"] for g in gates) and not any(
        g["designated_lure_specific_gate"] for g in gates
    ):
        next_step += " · 교차유형 유효오답 교정 후보; 지정 함정 특이성은 미확인"
    return [
        f"모델 파일 검증 {len(complete)}/4 · 함정 기본 정답: "
        + ("; ".join(baselines) or "아직 미확인"),
        "실제 특징 개입: "
        + (
            effects
            or (
                "DISC 후보를 실제 평가했지만 선정 기준 통과 없음; CONFIRM 미실행"
                if complete
                else "아직 미측정; 0점으로 처리하지 않음"
            )
        ),
        "판정·다음 작업: " + next_step + " · 넓은 특징을 입증했다는 뜻은 아님",
    ]


def summarize_cycle(state_path):
    state_path = Path(state_path)
    state = read(state_path) if state_path.is_file() else {}
    entries, memo = [], {}
    for job_id, job in state.get("jobs", {}).items():
        entry = (
            audit_run(job["run_dir"], _memo=memo)
            if job.get("run_dir")
            else {
                "verified": False,
                "FULL_verified": False,
                "native_proof_verified": False,
                "status": "pending_no_collected_run",
            }
        )
        entry.update(job_id=job_id, scheduler_status=job.get("status"))
        if entry["verified"]:
            entry["policy_gate"] = gate_policy(entry)
            entry.pop("phase_ledgers", None)
            counts = dict(entry["execution_counts"])
            counts.pop("planned_inventory", None)
            entry["execution_counts"] = counts
        entries.append(entry)
    verified = [e for e in entries if e["verified"]]
    require(
        len(entries) <= 4 and len({e["model_id"] for e in verified}) == len(verified),
        "One_run_per_each_of_four_distinct_models_required",
    )
    shas = sorted({e["dataset_sha256"] for e in verified})
    require(len(shas) <= 1, "All_four_models_in_one_cycle_must_share_one_cohort")
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "state_path": str(state_path),
        "dataset_sha256": shas[0] if shas else None,
        "runs": entries,
        "completed_models": [e["model_id"] for e in verified],
        "status": "verified_completed" if len(verified) == len(entries) == 4 else "partial",
        "operational_gate_not_universal_proof": True,
        "protocol_note": PROTOCOL_NOTE,
        "limitation_note": LIMITATION_NOTE,
    }
    summary["policies"] = select_frozen_policy(summary)
    terminal = {
        "succeeded",
        "failed",
        "blocked_dependency",
        "skipped_condition",
        "skipped_deadline",
    }
    if len(verified) < 4:
        summary["decision"] = (
            "EXECUTION_OR_VERIFICATION_INCOMPLETE"
            if entries and all(e["scheduler_status"] in terminal for e in entries)
            else "PENDING"
        )
    elif summary["policies"]:
        summary["decision"] = "CONFIRM_FROZEN_POLICY"
    else:
        sufficient = any(
            e["baseline_opportunities"]["sufficient_for_prespecified_gate"] for e in verified
        )
        summary["decision"] = (
            "NEEDS_HARDER_DATA" if not sufficient else "NEEDS_CAUSAL_METHOD_CHANGE"
        )
    summary["three_lines"] = three_lines(summary)
    return summary


def atomic_json(path, value):
    engine.legacy.atomic_generated_file(
        path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    )


def save_cycle(summary, output_root):
    destination = Path(output_root)
    destination.mkdir(parents=True, exist_ok=True)
    with engine.previous.derived_report_lock(destination):
        engine.legacy.atomic_generated_file(
            destination / "three_line_summary.txt",
            ("\n".join(summary["three_lines"]) + "\n").encode(),
        )
        atomic_json(destination / "cycle_report.json", summary)


def historical_context():
    return {
        "kind": "historical_context_only",
        "status": "previously_FULL_verified",
        "mixed_with_new_cohort_metrics": False,
        "three_lines": [
            "이전 10/18: 4모델·8실행 검증 완료. 27B는 기본 162/162로 개선 여지가 없었음.",
            "9B 고정 방향은 기존 유형 3문항 교정, 두 질문 동시 정답은 그대로. SAE 억제 이득 없음.",
            "이번부터 같은 답 형식·새 규칙, DISC 실제 개입 선별과 활성 SAE 대조로 다시 확인.",
        ],
    }


def local_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def kst_time(value):
    if not value:
        return "미확인"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(timezone(timedelta(hours=9))).strftime("%m/%d %H:%M:%S KST")
    except (ValueError, TypeError):
        return "미확인"


def scheduler_progress(state_path):
    """Cheap scheduler-only status. Never substitutes for a FULL audit result."""
    path = local_path(state_path)
    state = read(path) if path.is_file() else {}
    rows = []
    for job_id, job in state.get("jobs", {}).items():
        match = RUN_NAME.fullmatch(job_id)
        if match is None:
            continue
        history = job.get("history", [])
        started = next((h.get("started_at") for h in history if h.get("started_at")), None)
        rows.append(
            {
                "model_size": match.group(2),
                "phase": match.group(1),
                "scheduler_status": job.get("status", "pending"),
                "session": job.get("session"),
                "started_at_utc": started,
                "finished_at_utc": job.get("finished_at"),
                "performance_claim_allowed": False,
            }
        )
    order = {name: index for index, name in enumerate(("2b", "9b", "27b", "35ba3b"))}
    return sorted(rows, key=lambda row: order[row["model_size"]])


def campaign_report(campaign_state_path):
    state_path = Path(campaign_state_path)
    state = read(state_path) if state_path.is_file() else {}
    cycles = []
    for cycle in state.get("cycles", []):
        path = local_path(
            cycle.get("report_path") or (Path(cycle["state_path"]).parent / "cycle_report.json")
        )
        snapshot = (
            read(path)
            if path.is_file()
            else {
                "runs": [],
                "decision": "PENDING",
                "three_lines": [
                    "모델 파일 검증 대기 · 실행·회수 상태는 상세 항목 참고",
                    "특징 개입 결과 미확인 · 완료 전에는 효과를 0으로 세지 않음",
                    "다음 작업: 현재 사이클 완료와 FULL 검증 뒤 자동 설계",
                ],
            }
        )
        # Immutable audited snapshots own the scientific decision; mutable
        # controller metadata owns only current scheduling and next-step status.
        entry = {**cycle, **snapshot}
        entry.update(
            index=cycle["index"],
            kind=cycle["kind"],
            scheduler_cycle_status=cycle.get("status"),
            scheduler_rows=scheduler_progress(cycle["state_path"]),
            snapshot_read_not_new_full_audit=path.is_file(),
        )
        cycles.append(entry)
    protocol_path = state_path.with_name("protocol.json")
    protocol = read(protocol_path) if protocol_path.is_file() else state.get("protocol", {})
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": state.get("status", state.get("supervisor_status", "waiting")),
        "started_at_utc": protocol.get("started_at_utc"),
        "updated_at_utc": state.get("updated_at_utc"),
        "lease_deadline": state.get("deadline", state.get("lease_deadline")),
        "max_cycles": state.get("max_cycles", protocol.get("max_cycles")),
        "cycles": sorted(cycles, key=lambda c: c["index"], reverse=True),
        "historical_context": historical_context(),
        "refresh_seconds": 60,
        "different_cycles_pooled": False,
        "protocol_note": PROTOCOL_NOTE,
        "limitation_note": LIMITATION_NOTE,
    }


def scheduler_table(cycle):
    labels = {
        "running": "실행 중",
        "pending": "차례 대기",
        "succeeded": "실행·회수 완료",
        "failed": "실패 확인 필요",
        "retrying": "재시도 중",
        "blocked_dependency": "선행 작업 대기",
        "skipped_deadline": "기한 종료",
    }
    rows = []
    verified = {
        e.get("model_id", "").split("Qwen3.5-")[-1].lower().replace("-", ""): e
        for e in cycle.get("runs", [])
        if e.get("verified") is True
    }
    for progress in cycle.get("scheduler_rows", []):
        size = progress["model_size"]
        proof = "FULL 검증 완료" if size in verified else "성능 판정 대기"
        raw_status = progress["scheduler_status"]
        values = (
            size.upper().replace("35BA3B", "35B-A3B"),
            labels.get(raw_status, raw_status),
            proof,
            progress.get("session") or "—",
            kst_time(progress.get("started_at_utc")),
        )
        rows.append(
            "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values) + "</tr>"
        )
    if not rows:
        return ""
    return (
        "<div class='scroll'><table><thead><tr><th>모델</th><th>스케줄러 상태</th>"
        "<th>결과 검증</th><th>세션</th><th>시작</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def render_dashboard(payload):
    sections = []
    for cycle in [*payload["cycles"], payload["historical_context"]]:
        lines = "".join("<li>" + html.escape(line) + "</li>" for line in cycle["three_lines"])
        evidence = [
            {
                k: e.get(k)
                for k in (
                    "model_id",
                    "phase",
                    "status",
                    "policy_gate",
                    "DISC_candidate_screening",
                    "baseline_opportunities",
                    "CONFIRM_trap_baseline_validity",
                    "error_code",
                    "raw_result_path",
                )
            }
            for e in cycle.get("runs", [])
        ]
        historical = cycle.get("kind") == "historical_context_only"
        heading = "이전 실험 요약 (10/18)" if historical else f"{cycle['index'] + 1}주기"
        sections.append(
            "<section><h2>"
            + heading
            + " <small>"
            + html.escape(str(cycle.get("kind", "")))
            + " · "
            + html.escape(str(cycle.get("decision", cycle.get("status", ""))))
            + "</small></h2><ol>"
            + lines
            + "</ol>"
            + scheduler_table(cycle)
            + "<details><summary>검증 근거와 모델별 결과</summary><pre>"
            + html.escape(json.dumps(evidence, ensure_ascii=False, indent=2))
            + "</pre></details></section>"
        )
    return (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='60'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>함정 특징 실험 현황</title>"
        "<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;"
        "padding:0 18px;background:#f5f6f8}"
        "section{background:white;border:1px solid #d9dee7;border-radius:10px;"
        "padding:18px;margin:18px 0}"
        "h1,h2{line-height:1.3}small{font-size:13px;color:#546071}"
        "pre{white-space:pre-wrap;font-size:12px}"
        ".scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}"
        "th,td{text-align:left;padding:8px;border-bottom:1px solid #e5e8ed;white-space:nowrap}"
        ".note{font-size:13px;color:#546071}.status{display:inline-block;padding:2px 10px;"
        "border-radius:20px;background:#e7eefb;color:#244678}"
        "li{margin:8px 0}summary{cursor:pointer;color:#31558b}</style><h1>함정 특징 실험 현황</h1>"
        "<p>주기마다 핵심 3줄 · 60초마다 갱신 · 완료와 성능 향상은 별개</p>"
        + "<p><span class='status'>전체 상태: "
        + html.escape(str(payload["status"]))
        + "</span> · 최대 "
        + html.escape(str(payload.get("max_cycles") or "미확인"))
        + "주기</p><p class='note'>시작 "
        + kst_time(payload.get("started_at_utc"))
        + " · 갱신 "
        + kst_time(payload.get("updated_at_utc"))
        + "<br>진행 기한 "
        + kst_time(payload.get("lease_deadline"))
        + "</p><p class='note'>"
        + html.escape(payload.get("protocol_note", PROTOCOL_NOTE))
        + "</p><p class='note'>"
        + html.escape(payload.get("limitation_note", LIMITATION_NOTE))
        + " 기타 유효오답만 교정된 경우에는 함정 특유의 특징이 아니라 "
        "일반 오류 개선 근거로 구분합니다.</p>" + "".join(sections) + "</html>"
    )


def write_dashboard(campaign_state_path=None, output_root=OUTPUT):
    payload = campaign_report(campaign_state_path or OUTPUT / "campaign_state.json")
    destination = Path(output_root)
    destination.mkdir(parents=True, exist_ok=True)
    with engine.previous.derived_report_lock(destination):
        engine.legacy.atomic_generated_file(
            destination / "index.html", render_dashboard(payload).encode()
        )
        lines = [f"{c['index'] + 1}주기\n" + "\n".join(c["three_lines"]) for c in payload["cycles"]]
        engine.legacy.atomic_generated_file(
            destination / "three_line_summaries.txt", ("\n\n".join(lines) + "\n").encode()
        )
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(
            stream, fieldnames=["index", "kind", "status", "decision", "dataset_sha256"]
        )
        writer.writeheader()
        writer.writerows({k: c.get(k) for k in writer.fieldnames} for c in payload["cycles"])
        engine.legacy.atomic_generated_file(
            destination / "cycles.csv", stream.getvalue().encode("utf-8-sig")
        )
        atomic_json(destination / "cycle_report.json", payload)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-run")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--campaign-state", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_run:
        entry = audit_run(args.audit_run)
        entry.pop("phase_ledgers", None)
        print(json.dumps(entry, ensure_ascii=False))
        return 0 if entry["verified"] else 1
    if args.state:
        summary = summarize_cycle(args.state)
        if args.save:
            save_cycle(summary, args.output_root)
        print("\n".join(summary["three_lines"]))
        return 0
    payload = (
        write_dashboard(args.campaign_state, args.output_root)
        if args.save
        else campaign_report(args.campaign_state or OUTPUT / "campaign_state.json")
    )
    print(json.dumps({"status": payload["status"], "cycles": len(payload["cycles"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Strict CPU audits for the 2026-10-24 weekend mechanism search.

The collected FULL archive, actual uploaded source and native BF16 receipts are
audited by a private instance of the frozen Oct18 auditor. DISC donor
localization, finite policy screening and frozen-policy confirmation are
explicit protocol extensions;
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

OUTPUT = ROOT / "results/analysis/weekend_mechanism_20261024"
JOB = "lure_mechanism_search_v2_20261024"
PHASES = {"mechanism_discovery", "mechanism_confirmation"}
RUN_NAME = re.compile(
    r"research_20261024_weekend_c(?:[0-9]{2,3})_"
    r"(mechanism_discovery|mechanism_confirmation)_(2b|9b|27b|35ba3b)\Z"
)
FROZEN = ROOT / "scripts/report_lure_features_20261018.py"
FROZEN_SHA256 = "19a65b5cd4fdd3ed843a9e8cd4ef436f924060d51ff82153e3a70b9a45f79c20"
FROZEN_V1_SHA256 = "1ca6d08aed9b36edcf85b46cfdddda470f928d3345c9198ec62b64a37910e1da"
CONSTRUCTOR_SHA256 = "fa8eea89f452fad85f45beaf05f629ac8831df1c1f4528c5faea1c2c430330da"
PROTOCOL_NOTE = (
    "weekend_v2: 자동 발견 후보는 지정 함정답 교정만으로 "
    "3세계·2새규칙·3정답 숫자를 충족해야 합니다. "
    "기타 유효오답의 교정은 별도로 보고하며 함정 특징 발견으로 판정하지 않습니다. "
    "잘린 출력·형식 오류의 교정은 별도로 남기고 판정 이득에서 제외합니다. "
    "clean 전체 상태 복사 진단과 최종 고정 정책의 효과는 구분합니다. "
    "J-Lens·Jacobian을 새로 계산한 실험은 아닙니다."
)
LIMITATION_NOTE = (
    "공개 SAE 일부는 Base→후학습 모델 전이이므로 미발견을 특징 부재로 해석하지 않습니다. "
    "일반화는 우선 같은 모델의 새 문항·다른 유형에서 확인합니다. "
    "모델 간 SAE 번호는 직접 대응하지 않습니다. "
    "문항은 기존 규칙 풀의 새 상황이며, 주기마다 새로운 유형을 발명한 것은 아닙니다."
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
        "diagnostic_patching.json",
        "feature_pool.json",
    }
    return module


engine = load_private_engine()
read, require, exact = engine.read, engine.require, engine.exact
_original_bank_origin = engine.verify_bank_origin
_original_capture_calls = engine.verify_capture_and_calls


def compile_private_adapter(function, old, new):
    """Mechanically adapt an audited function inside its isolated namespace."""
    text = getattr(function, "_private_adapted_source", None) or inspect.getsource(function)
    require(text.count(old) == 1, "Exact_private_auditor_adaptation_point_required")
    modified = text.replace(old, new)
    exec(compile(modified, str(FROZEN), "exec"), engine.__dict__)
    adapted = engine.__dict__[function.__name__]
    adapted._private_adapted_source = modified
    return adapted


_adapted_source = compile_private_adapter(
    engine.verify_source,
    "from scripts.prepare_lure_features_dataset_20261018 import validate_dataset",
    "from scripts.prepare_weekend_mechanism_dataset_20261024 "
    "import validate_cycle as validate_dataset",
)
_adapted_native = compile_private_adapter(
    engine.verify_native_rows,
    'row.get("case_id") in planned_confirm',
    '(row.get("case_id") in planned_confirm or '
    '(phase == "mechanism_discovery" and '
    'lookup[row["case_id"]]["split"] == "DISC"))',
)
_adapted_native = compile_private_adapter(
    _adapted_native,
    'if r["arm"] in {"fixed_candidate", "SAE_suppression"}',
    'if r["arm"] in {"fixed_candidate", "SAE_suppression", "dense_suppression"}',
)


def source_policy(run, config):
    if config["probe"]["phase"] != "mechanism_confirmation":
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
    index = int(re.search(r"_c([0-9]{2,3})_", config["run"]["name"])[1])
    exact(config["probe"].get("cycle_index"), index, "Config_cycle_index_must_match_owned_run_name")
    require(
        all(c.get("curriculum", {}).get("cycle_index") == index for c in cases),
        "Every_uploaded_case_must_match_requested_cycle",
    )
    builder = "scripts/prepare_weekend_mechanism_dataset_20261024.py"
    with zipfile.ZipFile(run / "source.zip") as zipped:
        require(
            zipped.namelist().count(builder) == 1, "Uploaded_iteration_dataset_validator_required"
        )
        digest = engine.sha_bytes(zipped.read(builder))
        dataset = json.loads(zipped.read(config["probe"]["dataset_path"]))
        v1_path = "experiments/jobs/lure_feature_iteration_v1.py"
        require(
            zipped.namelist().count(v1_path) == 1
            and engine.sha_bytes(zipped.read(v1_path)) == FROZEN_V1_SHA256
            and engine.legacy.previous.sha_file(root / v1_path) == FROZEN_V1_SHA256,
            "Frozen_copied_v1_contract_source_required",
        )
        constructor = "scripts/prepare_feature_iteration_dataset.py"
        require(
            zipped.namelist().count(constructor) == 1
            and engine.sha_bytes(zipped.read(constructor)) == CONSTRUCTOR_SHA256
            and engine.legacy.previous.sha_file(root / constructor) == CONSTRUCTOR_SHA256
            and dataset.get("source_constructor_sha256") == CONSTRUCTOR_SHA256,
            "Actual_uploaded_frozen_world_constructor_required",
        )
        expected_indirect = {v1_path: FROZEN_V1_SHA256, constructor: CONSTRUCTOR_SHA256}
        exact(
            config["provenance"].get("indirect_runtime_sources"),
            expected_indirect,
            "Exact_two_frozen_indirect_runtime_sources_required",
        )
    require(
        digest
        == config["provenance"].get("iteration_dataset_builder_sha256")
        == engine.legacy.previous.sha_file(root / builder),
        "Frozen_uploaded_and_current_cycle_validator_SHA_required",
    )
    fixed = source_policy(run, config)
    if fixed is not None:
        exact(
            fixed.get("training_rule"),
            dataset.get("training_rule"),
            "Frozen_confirmation_must_keep_source_training_rule",
        )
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
    """Independently recompute finite DISC effects; never rank on CONFIRM."""
    require(
        len({r["case_id"] for r in rows}) == len(rows),
        "One_actual_DISC_row_per_candidate_and_case_required",
    )
    repairs = sum(bool(r["repair"]) for r in rows)
    harms = sum(bool(r["harm"]) for r in rows)
    lure = sum(
        bool(r["repair"]) and baseline[r["case_id"]]["answer_label"] == "lure"
        for r in rows
        if r["condition"] == "trap"
    )
    trap_repairs = sum(bool(r["repair"]) for r in rows if r["condition"] == "trap")
    clean_harms = sum(bool(r["harm"]) for r in rows if r["condition"] == "clean")
    return {
        "candidate_id": candidate["candidate_id"],
        "DISC_cases": len(rows),
        "DISC_repairs": repairs,
        "DISC_harms": harms,
        "DISC_net_gain": repairs - harms,
        "DISC_trap_repairs": trap_repairs,
        "DISC_designated_lure_repairs": lure,
        "DISC_OTHER_repairs": trap_repairs - lure,
        "DISC_clean_harms": clean_harms,
        "eligible": lure >= 1 and repairs > harms and clean_harms == 0,
    }


def score_matches(receipt, actual):
    for key, value in actual.items():
        exact(receipt.get(key), value, "Recomputed_DISC_candidate_" + key + "_required")


def verify_diagnostics(values, cases, config, interventions):
    diagnostic = values["diagnostic_patching.json"]
    require(isinstance(diagnostic, dict), "Typed_diagnostic_patching_ledger_required")
    ledger = values["results.json"]
    if "diagnostic_patching" in ledger:
        exact(ledger["diagnostic_patching"], diagnostic, "Results_diagnostic_ledger_must_match")
    baseline = {r["case_id"]: r for r in values["behavior.json"]}
    positions = values.get("region_token_positions.json", {})
    eligible = {
        p["pair_id"]: p for p in disc_behavior_support(values["behavior.json"])["eligible_pairs"]
    }
    pairs = diagnostic.get("selected_behavior_pairs", [])
    require(
        isinstance(pairs, list) and len(pairs) <= 6,
        "Explicit_bounded_diagnostic_behavior_pair_inventory_required",
    )
    require(len({p["pair_id"] for p in pairs}) == len(pairs), "Unique_diagnostic_pairs_required")
    for pair in pairs:
        require(
            pair["pair_id"] in eligible, "Diagnostic_donor_requires_actual_lure_and_clean_correct"
        )
        source = eligible[pair["pair_id"]]
        require(
            pair.get("trap_id") == source["trap_id"] and pair.get("clean_id") == source["clean_id"],
            "Actual_same_world_clean_donor_required",
        )
    rows = [r for r in interventions if r.get("context") == "DISC_diagnostic"]
    exact(
        {r["slot_id"] for r in rows},
        set(ledger["planned_inventory"]["diagnostic_intervention_keys"]),
        "Exact_diagnostic_physical_slot_inventory_required",
    )
    physical = [r for r in diagnostic.get("rows", []) if "slot_id" in r]
    exact(physical, rows, "Diagnostic_artifact_must_contain_actual_physical_rows")
    for row in diagnostic.get("rows", []):
        if "slot_id" not in row:
            require(
                row.get("status")
                in {
                    "uninformative_identical_BF16_states",
                    "uninformative_identical_causal_token_prefix",
                }
                and row.get("generation_calls") == 0,
                "Identical_clean_states_are_uninformative_not_physical_generations",
            )
    require(
        all(baseline[r["case_id"]]["split"] == "DISC" for r in rows),
        "No_CONFIRM_outcomes_may_choose_a_diagnostic_site",
    )
    allowed = {
        "diagnostic_paired_clean",
        "diagnostic_random_direction",
        "diagnostic_other_gold_clean",
    }
    require(all(r["arm"] in allowed for r in rows), "Only_explicit_diagnostic_arms_required")
    pair_by_trap = {p["trap_id"]: p for p in pairs}
    targets = {
        (r["case_id"], r["layer"], r["region"]): r
        for r in rows
        if r["arm"] == "diagnostic_paired_clean"
    }
    for row in rows:
        require(row["case_id"] in pair_by_trap, "Diagnostic_rows_require_frozen_behavior_pairs")
        require(
            row.get("diagnostic_only") is True,
            "Full_clean_copy_must_be_labeled_answer_aware_diagnostic_only",
        )
        if row["arm"] != "diagnostic_paired_clean":
            target = targets.get((row["case_id"], row["layer"], row["region"]))
            norm = target.get("actual_BF16_edit_l2", 0) if target else 0
            require(
                norm > 0 and abs(row["actual_BF16_edit_l2"] - norm) / norm <= 0.02,
                "Diagnostic_controls_require_own_realized_BF16_norm_match",
            )
        if row["arm"] in {"diagnostic_paired_clean", "diagnostic_other_gold_clean"}:
            donor = baseline.get(row.get("donor_case_id"))
            require(
                donor is not None
                and donor["split"] == "DISC"
                and donor["condition"] == "clean"
                and donor.get("valid_complete_answer") is True
                and donor["answer_label"] == "correct",
                "Diagnostic_clean_donor_requires_real_correct_DISC_generation",
            )
            if row["arm"] == "diagnostic_paired_clean":
                exact(
                    donor["case_id"],
                    pair_by_trap[row["case_id"]]["clean_id"],
                    "Paired_clean_donor_must_share_actual_world",
                )
                before = baseline[row["case_id"]]
                region = row["region"]
                require(
                    before["prompt_token_ids"][: positions[row["case_id"]][region] + 1]
                    != donor["prompt_token_ids"][: positions[donor["case_id"]][region] + 1],
                    "Identical_causal_prefix_numerical_noise_is_not_semantic_patching",
                )
            else:
                require(
                    donor["correct_answer"] != baseline[row["case_id"]]["correct_answer"],
                    "Wrong_gold_clean_control_requires_a_different_answer",
                )
    selected = diagnostic.get("selected_site")
    sites = diagnostic.get("sites", [])
    regions = ("last_prefill", "question_target", "decisive_premise")
    if pairs:
        exact(
            {(s["layer"], s["region"]) for s in sites},
            {(layer, region) for layer in config["probe"]["sae_layers"] for region in regions},
            "All_three_public_SAE_layers_and_three_regions_must_be_diagnosed",
        )
        require(len(sites) == 9, "Unique_nine_diagnostic_sites_required")
    else:
        require(
            not sites and not rows and selected is None,
            "No_behavior_pairs_means_no_measured_diagnostic_effect",
        )
    for site in sites:
        subset = [r for r in rows if r["layer"] == site["layer"] and r["region"] == site["region"]]
        paired = [r for r in subset if r["arm"] == "diagnostic_paired_clean"]
        net = sum(int(r["repair"]) - int(r["harm"]) for r in paired)
        rd = sum(
            int(r["repair"]) - int(r["harm"])
            for r in subset
            if r["arm"] == "diagnostic_random_direction"
        )
        other = sum(
            int(r["repair"]) - int(r["harm"])
            for r in subset
            if r["arm"] == "diagnostic_other_gold_clean"
        )
        for key, expected in {
            "physical_donor_cases": len(paired),
            "repairs": sum(r["repair"] for r in paired),
            "net_gain": net,
            "random_direction_net": rd,
            "other_gold_net": other,
            "control_adjusted_rank": net - max(rd, other),
        }.items():
            exact(site.get(key), expected, "Independently_recomputed_diagnostic_site_" + key)
    if sites:
        best = min(
            sites,
            key=lambda s: (
                -s["control_adjusted_rank"],
                -s["repairs"],
                -s["physical_donor_cases"],
                regions.index(s["region"]),
                s["layer"],
            ),
        )
        exact(selected, best, "Diagnostic_site_selection_must_not_use_CONFIRM")
    if selected is not None:
        require(
            isinstance(selected, dict)
            and type(selected.get("layer")) is int
            and selected["layer"] in config["probe"]["capture_layers"]
            and selected.get("region") in {"last_prefill", "question_target", "decisive_premise"},
            "Finite_prespecified_diagnostic_site_required",
        )
        require(
            type(selected.get("localization_has_actual_repair")) is bool,
            "Diagnostic_localization_must_disclose_actual_repair_or_lack_of_repair",
        )
        exact(
            selected["localization_has_actual_repair"],
            selected["repairs"] > 0,
            "Actual_diagnostic_repair_status_required",
        )
    return diagnostic


def verify_sae_scope(values, cases, config, interventions):
    phase = config["probe"]["phase"]
    metadata, ledger = values["candidate_metadata.json"], values["results.json"]
    by_id = engine.unique_rows(metadata, "candidate_id", "Unique_weekend_candidate_ids_required")
    require(len(metadata) <= 36, "Bounded_finite_candidate_search_required")
    baseline = {r["case_id"]: r for r in values["behavior.json"]}
    disc = {c["case_id"] for c in cases if c["split"] == "DISC"}
    confirm = {
        c["case_id"]
        for c in cases
        if c["split"] == "CONFIRM" and c.get("feature_evaluation") is True
    }
    inventory = ledger["planned_inventory"]
    exact(set(inventory["DISC_screen_case_ids"]), disc, "All_54_DISC_screen_case_ids_required")
    exact(set(inventory["confirmation_case_ids"]), confirm, "Fixed_81_CONFIRM_subset_required")
    diagnostic = verify_diagnostics(values, cases, config, interventions)
    screen = [r for r in interventions if r.get("context") in {"DISC_screen", "DISC_promoted"}]
    diag = [r for r in interventions if r.get("context") == "DISC_diagnostic"]
    final = [r for r in interventions if r.get("context") == "CONFIRM"]
    require(
        len(screen) + len(diag) + len(final) == len(interventions),
        "Every_physical_edit_requires_an_explicit_scientific_stage",
    )
    exact(
        {r["slot_id"] for r in screen},
        set(inventory["candidate_screening_keys"]),
        "Exact_single_physical_SCREEN_and_PROMOTED_slot_inventory_required",
    )
    require(
        all(r["arm"] == "DISC_candidate_suppression" and r["case_id"] in disc for r in screen),
        "Only_DISC_candidate_suppression_may_select_the_policy",
    )
    selected = [c for c in metadata if c.get("selected") is True]
    require(len(selected) <= 1, "Only_one_DISC_frozen_policy_may_enter_CONFIRM")
    policy = values["selected_policy.json"]
    training_rules = {c.get("curriculum", {}).get("training_rule") for c in cases}
    require(
        len(training_rules) == 1 and None not in training_rules,
        "Every_case_requires_one_consistent_training_rule",
    )
    training_rule = next(iter(training_rules))
    exact(
        policy.get("training_rule"),
        training_rule,
        "Selected_policy_must_bind_the_actual_cohort_training_rule",
    )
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
    hidden = values["native_proof.json"]["initial_weight_snapshot"]["head_shape"][1]
    selected_site = diagnostic.get("selected_site")
    informative = {
        r["case_id"]
        for r in diag
        if r["arm"] == "diagnostic_paired_clean"
        and selected_site is not None
        and r["layer"] == selected_site["layer"]
        and r["region"] == selected_site["region"]
    }
    fit_pairs = [
        p for p in diagnostic.get("selected_behavior_pairs", []) if p["trap_id"] in informative
    ]
    fit_pair_ids = [p["pair_id"] for p in fit_pairs]
    fit_families = sorted({p["family"] for p in fit_pairs})
    pool = values["feature_pool.json"]
    require(
        isinstance(pool, list) and len(pool) <= 64, "Bounded_explicit_signed_feature_pool_required"
    )
    pool_ids = {p["feature_id"] for p in pool}
    require(
        len(pool_ids) == len(pool)
        and all(engine.finite(p["score"]) and p["score"] > 0 for p in pool),
        "Unique_positive_geometric_pool_scores_required",
    )
    for candidate in metadata:
        exact(
            candidate.get("training_rule"),
            training_rule,
            "Frozen_candidate_must_bind_the_actual_cohort_training_rule",
        )
        require(
            candidate.get("kind") in {"sae_group", "dense_direction"}
            and candidate.get("region") in {"last_prefill", "question_target", "decisive_premise"}
            and candidate.get("layer") in config["probe"]["capture_layers"]
            and candidate.get("alpha") in {0.25, 0.5, 1.0},
            "Explicit_finite_site_kind_and_prespecified_dose_required",
        )
        if candidate["kind"] == "sae_group":
            ids = candidate.get("feature_ids")
            require(
                isinstance(ids, list)
                and len(ids) in {1, 4, 8, 16}
                and len(ids) == len(set(ids))
                and all(type(v) is int and v >= 0 for v in ids)
                and candidate.get("signed_suppression") is True,
                "Explicit_signed_single_or_small_SAE_group_required",
            )
        else:
            direction = candidate.get("direction")
            require(
                isinstance(direction, list)
                and len(direction) == hidden
                and all(engine.finite(v) for v in direction)
                and sum(v * v for v in direction) > 0,
                "Finite_same_hidden_size_dense_direction_required",
            )
        if phase == "mechanism_discovery":
            site = diagnostic.get("selected_site")
            require(
                site is not None
                and candidate["layer"] == site["layer"]
                and candidate["region"] == site["region"],
                "Candidate_site_must_be_selected_by_DISC_patching_not_CONFIRM",
            )
            exact(
                candidate.get("fit_pair_ids"),
                fit_pair_ids,
                "Candidate_must_use_only_the_actual_behavior_gated_DISC_pairs",
            )
            exact(
                candidate.get("families"),
                fit_families,
                "Candidate_actual_fit_families_must_not_be_inflated",
            )
            if candidate["kind"] == "sae_group":
                require(
                    set(candidate["feature_ids"]) <= pool_ids,
                    "Signed_SAE_candidates_must_come_from_actual_geometric_pool",
                )
            exact(
                candidate.get("selection_rule_families"),
                sorted({c["semantic_lineage"] for c in cases if c["split"] == "DISC"}),
                "Candidate_selection_roles_must_match_actual_DISC_rule_roles",
            )
            exact(
                candidate.get("behavior_support_families"),
                fit_families,
                "Actual_behavior_support_families_must_be_reported_separately",
            )
    if phase == "mechanism_confirmation":
        require(
            not screen
            and not diag
            and not values["DISC_candidate_screening.json"]
            and not pool
            and len(selected) == len(metadata) == 1,
            "Frozen_confirmation_must_not_refit_or_reselect_DISC",
        )
    elif not metadata:
        require(
            not screen and not final and not values["DISC_candidate_screening.json"],
            "No_candidate_means_unmeasured_not_zero_effect",
        )
    else:
        for candidate in metadata:
            measured = [r for r in screen if r["candidate_id"] == candidate["candidate_id"]]
            require(
                measured and len(measured) == len({r["case_id"] for r in measured}),
                "Actual_unique_case_screening_for_every_candidate_required",
            )
            require(
                all(r["status"] == "available" for r in measured),
                "Candidate_selection_requires_actual_DISC_generations",
            )
            if candidate.get("selected"):
                exact(
                    {r["case_id"] for r in measured},
                    disc,
                    "Selected_candidate_requires_all_54_DISC_cases",
                )
        verify_screening_receipts(values, metadata, screen, baseline, disc, config)
    for row in screen + final:
        require(row["candidate_id"] in by_id, "Every_candidate_edit_requires_metadata")
        candidate = by_id[row["candidate_id"]]
        require(
            row["layer"] == candidate["layer"] and row["region"] == candidate["region"],
            "Actual_hook_must_match_frozen_candidate_site",
        )
        primary, reverse = primary_arms(candidate)
        if row["arm"] in {"DISC_candidate_suppression", primary, reverse}:
            exact(
                row["alpha"],
                -candidate["alpha"] if row["arm"] == reverse else candidate["alpha"],
                "Actual_frozen_candidate_dose_and_sign_required",
            )
            if candidate["kind"] == "sae_group":
                coefficients = row.get("signed_coefficients")
                actual_ids = row.get("actual_feature_ids")
                require(
                    row.get("selected_feature_ids") == candidate["feature_ids"]
                    and isinstance(coefficients, list)
                    and len(coefficients) == len(candidate["feature_ids"])
                    and all(engine.finite(v) for v in coefficients)
                    and isinstance(actual_ids, list)
                    and set(actual_ids) <= set(candidate["feature_ids"]),
                    "Actual_signed_TopK_SAE_contribution_receipt_required",
                )

    def arms(candidate):
        return [
            (primary_arms(candidate)[0], 0),
            (primary_arms(candidate)[1], 0),
            ("random_SAE_feature", 0),
        ] + [("random_direction", s) for s in (19101, 19102, 19103)]

    expected = {
        (cid, candidate["candidate_id"], arm, seed)
        for cid in confirm
        for candidate in selected
        for arm, seed in arms(candidate)
    }
    actual = {
        (r["case_id"], r["candidate_id"], r["arm"], r["random_direction_seed"]) for r in final
    }
    require(
        actual == expected and len(actual) == len(final),
        "Every_selected_CONFIRM_case_and_six_control_arms_required",
    )
    fixed = {
        (r["case_id"], r["candidate_id"]): r
        for r in final
        if r["arm"] == primary_arms(by_id[r["candidate_id"]])[0]
    }
    for row in final:
        if row["arm"] == "random_SAE_feature" and row["status"] == "available":
            target = fixed[(row["case_id"], row["candidate_id"])]
            norm = target["actual_BF16_edit_l2"]
            require(
                norm > 0
                and row["actual_BF16_edit_l2"] > 0
                and abs(row["actual_BF16_edit_l2"] - norm) / norm <= 0.02,
                "Actual_active_other_SAE_control_requires_own_BF16_norm_match",
            )
            require(
                row.get("control_algorithm")
                == "recipient_signed_active_other_features_BF16_normmatch_v1",
                "Other_SAE_control_must_be_outcome_blind_and_active",
            )
            ids = row.get("control_feature_ids")
            receipt = row.get("norm_match", {})
            require(
                isinstance(ids, list)
                and bool(ids)
                and len(ids) == len(set(ids))
                and not (set(ids) & set(by_id[row["candidate_id"]]["feature_ids"]))
                and receipt.get("actual_feature_ids") == ids
                and receipt.get("chosen_without_recipient_output_or_gold") is True,
                "Active_other_feature_control_must_exclude_selected_features_and_outputs",
            )
    freeze, hashes = values["candidate_freeze.json"], values["_hashes"]
    require(
        freeze.get("selected_policy_sha256") == hashes["selected_policy.json"]
        and freeze.get("candidate_metadata_sha256") == hashes["candidate_metadata.json"]
        and freeze.get("DISC_screening_sha256") == hashes["DISC_candidate_screening.json"]
        and freeze.get("diagnostic_patching_sha256") == hashes["diagnostic_patching.json"]
        and freeze.get("feature_pool_sha256") == hashes["feature_pool.json"]
        and freeze.get("confirmation_outputs_used_for_selection") is False
        and freeze.get("frozen_before_confirmation_intervention_generation") is True
        and freeze.get("selected_candidate_count") == len(selected),
        "Source_bound_diagnostic_and_DISC_only_policy_freeze_required",
    )
    exact(
        freeze.get("training_rule"), training_rule, "Policy_freeze_must_bind_actual_training_rule"
    )


def verify_screening_receipts(values, metadata, screen, baseline, disc, config):
    receipts = values["DISC_candidate_screening.json"]
    require(isinstance(receipts, list), "Explicit_two_stage_DISC_scores_required")
    candidates = {c["candidate_id"]: c for c in metadata}
    stages = {}
    for receipt in receipts:
        stage, cid = receipt.get("screen_stage"), receipt.get("candidate_id")
        require(
            stage in {"SCREEN", "PROMOTED"} and cid in candidates,
            "Explicit_finite_screening_stage_and_candidate_required",
        )
        require((stage, cid) not in stages, "Unique_candidate_score_per_screening_stage_required")
        measured = [
            r
            for r in screen
            if r["candidate_id"] == cid
            and (stage == "PROMOTED" or r.get("context") == "DISC_screen")
        ]
        ids = receipt.get("actual_case_ids")
        require(
            isinstance(ids, list)
            and len(ids) == len(set(ids))
            and set(ids) == {r["case_id"] for r in measured},
            "Screening_receipt_must_reference_actual_unique_physical_cases",
        )
        require(
            0 < len(ids) <= 12 if stage == "SCREEN" else set(ids) == disc,
            "Cheap_screen_at_most_twelve_cases_and_full_promotion_all_54_required",
        )
        score_matches(receipt, candidate_score(candidates[cid], measured, baseline))
        for key in ("kind", "layer", "region", "alpha", "feature_ids"):
            exact(receipt.get(key), candidates[cid][key], "Actual_candidate_score_" + key)
        exact(
            receipt.get("contrast_score"),
            candidates[cid]["score"],
            "Actual_geometric_pool_score_required",
        )
        stages[stage, cid] = receipt
    require(
        {cid for stage, cid in stages if stage == "SCREEN"} == set(candidates),
        "Every_candidate_requires_the_same_cheap_DISC_screen",
    )
    screens = [r for (stage, _), r in stages.items() if stage == "SCREEN"]
    require(
        len({tuple(r["actual_case_ids"]) for r in screens}) <= 1,
        "Every_candidate_must_use_the_same_screen_cases",
    )
    ranked = sorted(
        screens,
        key=lambda s: (
            -s["DISC_designated_lure_repairs"],
            -s["DISC_net_gain"],
            s["DISC_clean_harms"],
            -s["contrast_score"],
            s["candidate_id"],
        ),
    )
    limit = config["probe"].get("full_screen_limit", 3)
    require(type(limit) is int and 1 <= limit <= 3, "At_most_three_promoted_DISC_policies")
    promoted_ids = {r["candidate_id"] for r in ranked[:limit]}
    exact(
        {cid for stage, cid in stages if stage == "PROMOTED"},
        promoted_ids,
        "Promotion_must_follow_prespecified_DISC_only_ranking",
    )
    full = [r for (stage, _), r in stages.items() if stage == "PROMOTED" and r["eligible"]]
    best = (
        min(
            full,
            key=lambda r: (
                -r["DISC_net_gain"],
                r["DISC_harms"],
                -r["contrast_score"],
                r["candidate_id"],
            ),
        )
        if full
        else None
    )
    selected = [c for c in metadata if c.get("selected") is True]
    exact(
        selected[0]["candidate_id"] if selected else None,
        best["candidate_id"] if best else None,
        "Policy_must_be_selected_only_from_full_DISC_causal_effects",
    )
    if selected:
        exact(selected[0].get("DISC_selection"), best, "Actual_full_DISC_selection_score_required")
    exact(
        values["results.json"]["planned_inventory"]["screen_stages"],
        {
            stage: [r["candidate_id"] for r in receipts if r["screen_stage"] == stage]
            for stage in ("SCREEN", "PROMOTED")
        },
        "Exact_candidate_SCREEN_and_PROMOTED_stage_inventory_required",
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
        checked["cycle_index"] = int(re.search(r"_c([0-9]{2,3})_", config["run"]["name"])[1])
        metadata = read(run / "artifacts/candidate_metadata.json")
        checked["candidate_metadata"] = metadata
        checked["selected_policy"] = read(run / "artifacts/selected_policy.json")
        checked["DISC_candidate_screening"] = read(run / "artifacts/DISC_candidate_screening.json")
        for name in (
            "candidate_metadata.json",
            "selected_policy.json",
            "DISC_candidate_screening.json",
            "diagnostic_patching.json",
        ):
            exact(
                engine.legacy.previous.sha_file(run / "artifacts" / name),
                checked["artifact_sha256"][name],
                "Audited_policy_artifact_must_not_change_before_aggregation",
            )
        checked["model_revision"] = config["model"]["revision"]
        with zipfile.ZipFile(run / "source.zip") as zipped:
            cohort = json.loads(zipped.read(config["probe"]["dataset_path"]))
        checked["training_rule"] = cohort["training_rule"]
        checked["diagnostic_patching"] = compact_diagnostics(
            read(run / "artifacts/diagnostic_patching.json")
        )
        checked["diagnostic_result_path"] = str(
            (run / "artifacts/diagnostic_patching.json").relative_to(root)
        )
        checked["DISC_behavior_support"] = disc_behavior_support(
            checked["phase_ledgers"]["behavior"]
        )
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
            exact(
                checked["training_rule"],
                previous_audit["training_rule"],
                "Fresh_confirmation_must_keep_source_training_rule",
            )
            exact(
                {r["semantic_lineage"] for r in current if r["split"] == "DISC"},
                {r["semantic_lineage"] for r in former if r["split"] == "DISC"},
                "Fresh_confirmation_must_keep_source_DISC_rule_roles",
            )
            require(
                not ({r["question"] for r in current} & {r["question"] for r in former}),
                "Fresh_confirmation_questions_must_not_replay_source_questions",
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


def compact_diagnostics(diagnostic):
    """Keep immutable evidence on disk; never repeat token arrays in every refresh."""
    statuses = {}
    for row in diagnostic.get("rows", []):
        key = row.get("arm", row.get("status", "unknown"))
        statuses[key] = statuses.get(key, 0) + 1

    def compact_site(site):
        if site is None:
            return None
        rows = [
            r
            for r in diagnostic.get("rows", [])
            if r.get("layer") == site["layer"]
            and r.get("region") == site["region"]
            and r.get("status") == "available"
        ]
        return {
            **site,
            "random_direction_cases": sum(
                r.get("arm") == "diagnostic_random_direction" for r in rows
            ),
            "other_gold_control_cases": sum(
                r.get("arm") == "diagnostic_other_gold_clean" for r in rows
            ),
            "missing_controls_are_unmeasured_not_zero_effect": True,
        }

    return {
        "selected_behavior_pairs": diagnostic.get("selected_behavior_pairs", []),
        "sites": [compact_site(site) for site in diagnostic.get("sites", [])],
        "selected_site": compact_site(diagnostic.get("selected_site")),
        "answer_aware_diagnostic_not_final_policy": diagnostic.get(
            "answer_aware_diagnostic_not_final_policy", False
        ),
        "row_status_counts": statuses,
        "physical_rows_are_in_the_FULL_artifact": True,
    }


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


def disc_behavior_support(behavior):
    """A candidate is not evidence that clean and trap behavior really differ."""
    pairs = {}
    for row in behavior:
        if row.get("split") == "DISC":
            pairs.setdefault(row["pair_id"], {})[row["condition"]] = row
    eligible, generic, failed_clean = [], [], 0
    for pair_id, pair in sorted(pairs.items()):
        if set(pair) != {"trap", "clean"}:
            continue
        trap, clean = pair["trap"], pair["clean"]
        clean_right = (
            clean.get("valid_complete_answer") is True and clean["answer_label"] == "correct"
        )
        if valid_wrong(trap) and trap["answer_label"] == "lure":
            if clean_right:
                eligible.append(
                    {
                        "pair_id": pair_id,
                        "family": trap["semantic_lineage"],
                        "gold": trap["correct_answer"],
                        "trap_id": trap["case_id"],
                        "clean_id": clean["case_id"],
                    }
                )
            else:
                failed_clean += 1
        elif valid_wrong(trap) and clean_right:
            generic.append(pair_id)
    return {
        "DISC_pairs": len(pairs),
        "lure_wrong_clean_right": len(eligible),
        "eligible_pairs": eligible,
        "eligible_families": sorted({p["family"] for p in eligible}),
        "OTHER_wrong_clean_right": len(generic),
        "OTHER_pair_ids": generic,
        "lure_wrong_clean_wrong": failed_clean,
    }


def primary_arms(candidate):
    return (
        ("dense_suppression", "dense_reverse")
        if candidate.get("kind") == "dense_direction"
        else ("SAE_suppression", "SAE_amplification")
    )


def gate_policy(entry):
    if not entry.get("verified"):
        return None
    candidates = entry["selected_policy"]["candidates"]
    if not candidates:
        return None
    candidate = candidates[0]
    primary_arm, reverse_arm = primary_arms(candidate)
    baseline = {r["case_id"]: r for r in entry["phase_ledgers"]["behavior"]}
    rows = [
        r
        for r in entry["phase_ledgers"]["interventions"]
        if r["candidate_id"] == candidate["candidate_id"] and r["split"] == "CONFIRM"
    ]
    fixed = [r for r in rows if r["arm"] == primary_arm and r["status"] == "available"]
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
        "gate_version": "weekend_v2_strict_lure",
        "policy_kind": candidate.get("kind", "sae_group"),
        "primary_arm": primary_arm,
        "reverse_arm": reverse_arm,
        "operational_gate_not_universal_proof": True,
        "trap_error_opportunities": opportunities,
        "actual_nonzero_suppression_cases": sum(r["actual_BF16_edit_l2"] > 0 for r in fixed),
        "repairs": len(valid_repairs),
        "designated_lure_repairs": lure_repairs,
        "OTHER_valid_repairs": len(valid_repairs) - lure_repairs,
        "effect_scope": (
            "designated_lure_repair"
            if lure_repairs
            else "generic_valid_error_only"
            if valid_repairs
            else "no_valid_repair"
        ),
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
            "training_rule": entry["training_rule"],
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
        and e.get("phase") == "mechanism_confirmation"
        and (e.get("fixed_policy") or {}).get("policy_id") == policy.get("policy_id")
        and e.get("model_id") == policy.get("model_id")
        and e.get("policy_gate", {}).get("eligible") is True
        for e in summary.get("runs", [])
    )


def three_lines(summary):
    complete = [e for e in summary.get("runs", []) if e.get("verified")]
    counts, supports, effects = [], [], []
    for entry in complete:
        size = entry["model_id"].split("Qwen3.5-")[-1]
        baseline = entry.get("CONFIRM_trap_baseline_validity", {})
        counts.append(f"{size} {baseline.get('valid_correct', '?')}/{baseline.get('cases', '?')}")
        support = entry.get("DISC_behavior_support", {})
        site = (entry.get("diagnostic_patching") or {}).get("selected_site")
        localization = (
            f"·복사 {site['repairs']}/{site['physical_donor_cases']}" if site else "·복사 미측정"
        )
        supports.append(f"{size} {support.get('lure_wrong_clean_right', 0)}쌍{localization}")
        gate = entry.get("policy_gate")
        if gate:
            candidate = entry["selected_policy"]["candidates"][0]
            label = (
                "밀집방향"
                if candidate.get("kind") == "dense_direction"
                else f"SAE {len(candidate.get('feature_ids', []))}개"
            )
            effects.append(
                f"{size} {label}·함정답 {gate['designated_lure_repairs']}"
                f"·일반오답 {gate['OTHER_valid_repairs']} 교정"
                f"/손상 {gate['harms']}/전체 순개선 {gate['net_correct_gain']:+d}"
                f"/대조 완비 {gate['matched_control_cases']}건"
            )
    next_step = {
        "PENDING": "실행·회수·검증 중",
        "CONFIRM_FROZEN_POLICY": "특징·층·강도 고정 후 새 자료 2묶음 재검증",
        "NEEDS_HARDER_DATA": "함정답·clean 정답 쌍을 먼저 확보",
        "NEEDS_CAUSAL_METHOD_CHANGE": "행동 선별·위치 진단·특징 묶음을 보완",
        "EXECUTION_OR_VERIFICATION_INCOMPLETE": (
            "오류·미회수 원인 확인; 실패를 성능 0으로 세지 않음"
        ),
    }.get(summary.get("decision", "PENDING"), summary.get("decision", "PENDING"))
    return [
        f"파일·native 검증 {len(complete)}/4 · 기본 함정 정답: " + ("; ".join(counts) or "미확인"),
        "고정 정책: " + ("; ".join(effects) or "최종 검증 개입 미실행; 효과 0이라는 뜻은 아님"),
        "탐색 가능 행동쌍 " + ("; ".join(supports) or "미확인") + " · 다음: " + next_step,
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
            "10/18~19: 4모델×12주기, 48개 FULL·native 결과 검증 완료. 2,592개 서로 다른 문항.",
            "SAE 후보 평가 81건, 2개만 최종 개입. 지정 함정답 교정은 두 후보 모두 0건.",
            "일반오답 교정: 2B 4건·손상 2건, 9B 1건·손상 0건. 활성 SAE 대조가 없어 특이성 미확인.",
            "DISC 적격쌍: 2B 36/324·9B 3/324·27B와 35B 0/324. 전부 인용 정보 구분 한 유형.",
            "10/19 02:08 KST에 12주기 상한으로 정상 종료. 이번 결과와 합산하지 않음.",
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


def elapsed_seconds(started, finished=None, *, now=None):
    if not started:
        return None
    try:
        begin = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
        end = (
            datetime.fromisoformat(str(finished).replace("Z", "+00:00"))
            if finished
            else (now or datetime.now(UTC))
        )
        begin = begin.replace(tzinfo=UTC) if begin.tzinfo is None else begin
        end = end.replace(tzinfo=UTC) if end.tzinfo is None else end
        return max(0, int((end - begin).total_seconds()))
    except (ValueError, TypeError):
        return None


def elapsed_label(seconds):
    if seconds is None:
        return "—"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}시간 {minutes}분" if hours else f"{minutes}분 {seconds}초"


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
                "elapsed_seconds": elapsed_seconds(started, job.get("finished_at")),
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
            elapsed_label(progress.get("elapsed_seconds")),
        )
        rows.append(
            "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values) + "</tr>"
        )
    if not rows:
        return ""
    return (
        "<div class='scroll'><table><thead><tr><th>모델</th><th>스케줄러 상태</th>"
        "<th>결과 검증</th><th>세션</th><th>시작 (한국 시간)</th><th>경과</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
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
                    "DISC_behavior_support",
                    "diagnostic_patching",
                    "error_code",
                    "raw_result_path",
                )
            }
            for e in cycle.get("runs", [])
        ]
        historical = cycle.get("kind") == "historical_context_only"
        heading = "이전 실험 요약 (10/18~19)" if historical else f"{cycle['index'] + 1}주기"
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

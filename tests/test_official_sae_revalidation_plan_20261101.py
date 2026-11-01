"""Static design-contract regressions: no models, downloads, queues or GPU work."""

import copy
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "experiments/plans/official_sae_revalidation_20261101.json"


@pytest.fixture
def plan():
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def _phase(plan, phase_id):
    return next(p for p in plan["phases"] if p["id"] == phase_id)


def _validate_budget(plan):
    """Validate preregistration invariants, not a runnable experiment scheduler."""
    pilot = plan["data_contract"]["pilot"]
    budget = plan["budget_policy"]
    selection = budget["selection"]
    assert pilot["input_count"] == 24 == budget["fixed_denominator_per_cap_per_model"]
    assert pilot["pair_count"] * 2 == pilot["input_count"]
    assert pilot["semantic_subtype_count"] * pilot["pairs_per_subtype"] == 12
    assert pilot["inputs_per_subtype"] == 8
    assert budget["primary_caps"] == [1024, 2048, 4096, 8192]
    assert budget["historical_512"] == {"role": "historical_reference_only", "rerun": False}
    assert selection["unit"] == "smallest_common_cap_passing_all_four_models"
    assert selection["overall_natural_completion_minimum"] == 0.95
    assert selection["per_subtype_natural_completion_minimum"] == 0.8
    assert math.ceil(24 * selection["overall_natural_completion_minimum"]) == 23
    assert math.ceil(8 * selection["per_subtype_natural_completion_minimum"]) == 7
    assert selection["minimum_completed_of_24"] == 23
    assert selection["minimum_completed_of_8_per_subtype"] == 7
    assert selection["completion_state_counted"] == "natural_final"
    assert selection["natural_stop_without_final_counts_as_completed"] is False
    assert selection["uses_accuracy"] is False
    assert budget["rerun_wrong_but_completed_inputs_for_larger_budget"] is False
    assert budget["sum_cost_across_all_actual_attempts"] is True
    assert budget["rescue"]["cap"] == 16384
    assert budget["rescue"]["select_by_wrong_answer"] is False
    assert budget["rescue"]["promote_to_primary_cap_without_new_design"] is False
    assert budget["rescue"]["extend_beyond_16384_automatically"] is False


def _all_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def test_plan_is_design_only_not_a_queue(plan):
    assert plan["schema_version"] == 1
    assert plan["status"] == "planned_not_executable"
    assert plan["execution_authorized"] is False
    permissions = plan["authorization"]
    assert permissions["scope"] == "code_and_experiment_design_only"
    for key in (
        "gpu_launch", "queue_mutation", "remote_allocation_or_stop", "paid_api_calls",
        "notion_write", "existing_frozen_source_mutation",
    ):
        assert permissions[key] is False
    assert permissions["new_execution_authority_required"] is True
    assert not {"jobs", "sessions", "argv", "command", "commands"} & set(_all_keys(plan))
    gate = plan["launch_gate"]
    assert gate["status"] == "BLOCKED_DESIGN_ONLY"
    assert gate["all_phases_executable_now"] is False
    assert gate["this_document_is_a_queue_or_launch_manifest"] is False
    assert gate["fabricated_execution_receipts_or_results"] is False
    assert gate["later_phase_gates_are_not_prerequisites_for_earlier_phase_execution"] is True
    assert "new_user_execution_authority" in gate["global_required"]
    assert "frozen_p3_fidelity_thresholds" not in gate["global_required"]
    assert "fresh_confirmation_hash_disjointness" not in gate["global_required"]
    assert "validated_budget_worker_or_separate_fixed_sweep" in (
        gate["phase_specific_required"]["P2"]
    )
    assert "implemented_all_layer_localizer" in gate["phase_specific_required"]["P4"]
    assert "fresh_confirmation_hash_disjointness" in gate["phase_specific_required"]["P5"]


def test_four_posttrained_models_have_model_specific_sae_widths(plan):
    expected = {
        "2b": ("Qwen/Qwen3.5-2B", 24, 2048, 32768, [17, 20, 23]),
        "9b": ("Qwen/Qwen3.5-9B", 32, 4096, 65536, [23, 27, 31]),
        "27b": ("Qwen/Qwen3.5-27B", 64, 5120, 81920, [47, 55, 63]),
        "35ba3b": ("Qwen/Qwen3.5-35B-A3B", 40, 2048, 32768, [29, 34, 39]),
    }
    assert len(plan["models"]) == len(expected)
    assert {m["key"] for m in plan["models"]} == set(expected)
    for model in plan["models"]:
        model_id, layers, hidden, latent, controls = expected[model["key"]]
        assert model["model_id"] == model_id
        assert model["target_kind"] == "posttrained"
        assert model["layers"] == layers
        assert model["hidden_width"] == hidden
        assert model["latent_width"] == latent == 16 * hidden
        assert model["historical_late_layer_control"] == controls
        assert all(0 <= layer < layers for layer in controls)
        assert model["model_revision"] is None
        assert model["sae_revision"] is None
        if model["key"] != "27b":
            assert model["sae_training_model"].endswith("-Base")
            assert "requires_measured_fidelity" in model["transfer_status"]
        else:
            assert model["sae_training_model"] == model_id
            assert "unattested" in model["transfer_status"]


def test_official_app_math_and_model_card_difference_are_explicit(plan):
    encoder = plan["encoder_contract"]
    assert encoder["encoding_id"] == (
        "qwen_scope_uncentered_relu_value_topk_fp32_stable_feature_id_v1"
    )
    assert encoder["preactivation"] == "h @ W_enc.T + b_enc"
    assert encoder["subtract_decoder_bias"] is False
    assert encoder["relu_before_topk"] is True
    assert encoder["rank_by_absolute_value"] is False
    assert encoder["top_k"] == 50
    assert encoder["computation_dtype"] == "float32"
    assert "zero_padding_is_not_firing" in encoder["active_feature_rule"]
    assert "omit ReLU" in encoder["model_card_difference"]
    assert encoder["same_feature_id_across_models_or_layers_is_not_semantic_identity"] is True
    assert plan["objective"]["legacy_sae_results_are_not_relabelled_as_official"] is True


def test_no_pending_freeze_is_falsely_presented_as_ready(plan):
    bundle = plan["source_bundle_contract"]
    assert bundle["status"] == "NOT_READY"
    for key in (
        "source_bundle_sha256", "generation_protocol_sha256", "independent_audit_receipt_sha256",
    ):
        assert bundle[key] is None
    for key in (
        "corrected_native_auditor_ready", "corrected_packager_ready",
        "all_layer_localizer_ready", "completed_alias_reuse_validated",
    ):
        assert bundle[key] is False
    for key in (
        "entry_point_control_path", "config_preparer_control_path", "cpu_encoder_auditor_path",
    ):
        assert (ROOT / bundle[key]).is_file()
    assert (ROOT / plan["encoder_contract"]["module_path"]).is_file()
    assert _phase(plan, "P0")["gpu_launch_blocked"] is True
    assert "independent_native_auditor" in _phase(plan, "P0")["required_before_gpu"]


def test_fixed_disc_pilot_is_balanced_and_outcome_blind(plan):
    data = plan["data_contract"]
    pilot = data["pilot"]
    assert data["same_input_bytes_and_ids_for_all_four_models"] is True
    assert data["calibration_and_selection_split"] == "DISC"
    assert pilot["split"] == "DISC"
    assert pilot["members_per_pair"] == ["trap", "clean"]
    assert pilot["minimum_distinct_worlds"] >= 2
    assert pilot["subtypes_are_not_three_broad_taxonomy_types"] is True
    assert pilot["select_before_outcomes"] is True
    assert pilot["select_only_historical_successes_or_failures"] is False
    assert pilot["preserve_pair_and_subtype_balance"] is True
    assert pilot["status"] == "NOT_FROZEN"
    for key in ("subtype_ids", "input_ids", "dataset_sha256", "selection_rule_sha256"):
        assert pilot[key] is None
    assert data["historical_c00_use"] == "compatibility_historical_regression_only"
    rescue = data["historical_truncation_rescue"]
    assert rescue["pooled_with_fixed_pilot"] is False
    assert rescue["eligible_for_primary_budget_selection"] is False


def test_budget_selection_uses_completion_not_accuracy(plan):
    _validate_budget(plan)
    selection = plan["budget_policy"]["selection"]
    assert "not_population" in selection["basis"]
    assert "inconclusive" in selection["if_no_common_cap_passes"]
    assert selection["inconclusive_implies_zero_model_effect_or_no_features"] is False


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("budget_policy", "primary_caps", [512, 1024, 8192]),
        ("budget_policy", "fixed_denominator_per_cap_per_model", 12),
        ("budget_policy", "rerun_wrong_but_completed_inputs_for_larger_budget", True),
        ("selection", "uses_accuracy", True),
        ("selection", "overall_natural_completion_minimum", 0.8),
        ("selection", "per_subtype_natural_completion_minimum", 0.9),
        ("rescue", "select_by_wrong_answer", True),
        ("rescue", "extend_beyond_16384_automatically", True),
    ],
)
def test_budget_contract_rejects_drift(plan, section, key, bad_value):
    changed = copy.deepcopy(plan)
    target = changed["budget_policy"]
    if section != "budget_policy":
        target = target[section]
    target[key] = bad_value
    with pytest.raises(AssertionError):
        _validate_budget(changed)


def test_completed_aliases_do_not_create_fake_repetitions_cost_or_convergence(plan):
    budget = plan["budget_policy"]
    assert budget["primary_mode"] == "validated_completed_alias_cascade"
    assert budget["initial_cap_generates_all_fixed_inputs"] is True
    assert budget["later_cap_regenerates"] == (
        "only_cases_truncated_at_the_immediately_preceding_cap"
    )
    reuse = budget["completed_case_reuse"]
    for key in (
        "requires_worker_validation_before_execution",
        "same_model_revision_input_bytes_prompt_and_protocol_except_cap",
        "verify_source_attempt_and_output_hash",
        "source_must_be_naturally_completed_not_truncated",
        "record_original_attempt_id_and_source_cap",
    ):
        assert reuse[key] is True
    for key in ("alias_is_new_generation", "alias_is_independent_trial",
                "alias_proves_answer_convergence"):
        assert reuse[key] is False
    assert reuse["alias_incremental_generation_cost"] == 0
    fallback = budget["fallback_if_reuse_unvalidated"]
    assert fallback["mode"] == "separately_preregistered_fixed_sweep_no_alias"
    assert fallback["all_24_inputs_generated_at_each_cap"] is True
    assert fallback["mix_with_cascade_results"] is False
    assert fallback["requires_new_protocol_freeze_before_execution"] is True


def test_natural_greedy_and_forced_closing_are_separate(plan):
    protocol = plan["reasoning_protocol"]
    assert protocol["primary_arm"] == "natural_reasoning_on"
    assert protocol["primary_decoding"] == {
        "do_sample": False, "num_beams": 1, "runs_per_input_per_cap": 1,
    }
    assert protocol["forced_think_closing_arm"] == "separate_diagnostic_not_pooled"
    assert protocol["max_new_tokens_counts"].startswith("entire_generated_continuation")
    assert protocol["quantization"] is False
    assert protocol["cpu_or_disk_weight_offload"] is False
    assert "without_silently_early_stopping" in protocol["loop_detection"]
    sampling = protocol["recommended_sampling_diagnostic"]
    assert sampling["enabled_by_default"] is False
    assert sampling["pooled_with_primary_greedy"] is False
    assert sampling["parameters"] is None


def test_censoring_denominators_and_all_attempt_costs_are_explicit(plan):
    metrics = plan["metrics_and_censoring"]
    assert metrics["truncated_or_missing_is_wrong"] is False
    assert metrics["truncated_with_apparent_answer_is_still_censored_for_primary_scoring"] is True
    assert metrics["missing_or_censored_imputed_as_zero_effect"] is False
    assert metrics["fixed_input_denominator_always_visible"] == 24
    assert "naturally_completed_valid_answers_only" in metrics["conditional_accuracy_denominator"]
    assert metrics["correct_over_all_24_label"] == "success_coverage_not_accuracy"
    assert "unscored_censored" in metrics["answer_states"]
    assert "unscored_missing" in metrics["answer_states"]
    assert metrics["sum_each_actual_attempt_once"] == [
        "generated_tokens", "repeated_prompt_tokens", "generation_wall_seconds",
    ]
    assert metrics["report_cumulative_cost_including_failed_and_truncated_attempts"] is True
    assert metrics["report_actual_generation_count_alias_count_and_native_call_count_separately"]


def test_phases_preserve_fidelity_localization_then_frozen_confirmation(plan):
    assert [p["id"] for p in plan["phases"]] == [f"P{i}" for i in range(6)]
    for i, phase in enumerate(plan["phases"]):
        assert phase["depends_on"] == ([] if i == 0 else [f"P{i - 1}"])
        assert phase["status"].startswith("planned")
    p1 = _phase(plan, "P1")
    assert p1["device"] == "cpu" and p1["split"] == "DISC"
    assert p1["synthetic_unit_tests_replace_actual_calibration"] is False
    assert p1["calibration_establishes_feature_semantics_or_causality"] is False
    assert "model_card_uncentered_value_topk_without_relu" in p1["comparators"]
    p3 = _phase(plan, "P3")
    assert p3["arms"] == ["untouched_native", "identity_hook", "full_sae_reconstruction_only"]
    assert p3["optional_diagnostic_arms"] == [
        "zero_reconstruction_control", "norm_matched_random_reconstruction_control",
    ]
    assert p3["acceptance_thresholds"] is None
    assert p3["freeze_per_model_thresholds_before_confirmation"] is True
    assert p3["reconstruction_only_is_steering_success"] is False
    assert p3["feature_suppression_preserves_unmodelled_residual"].startswith("h_prime = h -")
    p4 = _phase(plan, "P4")
    assert p4["coarse_localization_scope"] == "all_zero_based_block_outputs_for_each_model"
    assert p4["coarse_capture_requires_loading_sae_at_every_layer"] is False
    assert p4["readout_backend"].startswith("NOT_READY_explicit_raw_readout_or_separately_")
    assert "not_first_token_when_shared_prefix" in p4["answer_score"]
    assert p4["current_worker_exact_sae_layer_count"] == 3
    assert p4["current_three_layer_worker_supports_all_layer_discovery"] is False
    assert p4["all_layer_worker_status"] == "NOT_READY"
    assert p4["readout_absolute_size_or_change_is_causal_influence_proof"] is False
    assert p4["answer_aware_donor_patching_is_deployable_steering"] is False


def test_confirmation_requires_new_world_and_template_hashes_and_frozen_policy(plan):
    data = plan["data_contract"]
    confirm = data["fresh_confirmation"]
    assert data["historical_seen_confirm_eligible_for_new_confirmation"] is False
    assert confirm["require_unseen_worlds"] and confirm["require_unseen_templates"]
    assert confirm["require_world_and_template_hash_disjointness_checks"] is True
    assert confirm["freeze_after_candidate_policy_before_evaluation"] is True
    assert confirm["existing_seen_confirm_reuse"] is False
    assert confirm["status"] == "NOT_CREATED"
    for key in ("dataset_sha256", "world_manifest_sha256", "template_manifest_sha256"):
        assert confirm[key] is None
    p5 = _phase(plan, "P5")
    assert p5["split"] == "fresh_CONFIRM"
    for key in (
        "refit_on_confirmation", "old_seen_confirmation_reuse", "pool_legacy_encoder_policies",
    ):
        assert p5[key] is False
    assert {"feature_ids", "layers_and_token_regions", "suppression_strength",
            "encoder_id", "control_algorithm", "generation_and_output_budget_off_and_on",
            "decoding_protocol"} <= set(p5["freeze_before_confirmation"])
    assert {"native_baseline", "identity_sham", "reverse_direction",
            "norm_matched_random_direction", "norm_matched_random_features",
            "recipient_active_other_sae_features"} <= set(p5["controls"])


def test_disc_fit_eligibility_and_finite_candidate_production_are_explicit(plan):
    p4 = _phase(plan, "P4")
    eligibility = p4["fit_pair_eligibility"]
    assert eligibility["split"] == "DISC"
    assert eligibility["off_trap_answer"] == "valid_designated_lure"
    assert eligibility["off_clean_answer"] == "valid_oracle"
    assert "not_an_implicit_eligibility_filter" in (
        eligibility["natural_on_completion_and_correctness"]
    )
    assert eligibility["unfinished_natural_on_is_failure"] is False
    assert eligibility["replace_budget_pilot_with_success_selected_inputs"] is False
    assert "new_disc_then_freeze_and_revalidate" in eligibility["insufficient_eligible_pairs"]
    production = p4["candidate_production"]
    assert production["status"].startswith("NOT_READY")
    assert production["stages"] == [
        "disc_feature_fit", "finite_ablation", "disc_candidate_selection", "policy_freeze",
    ]
    assert production["fit_signal_is_causal_proof"] is False
    assert production["uses_confirmation_outcomes"] is False
    assert production["keep_pairs_and_worlds_together_in_disc_fit_selection_partition"] is True
    assert production["finite_search_contract_sha256"] is None
    assert {"candidate_feature_and_group_grid", "strength_grid", "maximum_evaluations",
            "clean_damage_tolerance", "matched_control_advantage_rule", "stable_tie_break"} <= set(
        production["freeze_before_effect_screen"]
    )
    assert "designated_lure_recovery" in production["selection_rule"]
    assert "frozen_finite_disc_feature_search_contract" in (
        plan["launch_gate"]["phase_specific_required"]["P4"]
    )


def test_primary_designated_lure_effect_is_not_all_wrong_or_clean_cf_flip_count(plan):
    accounting = _phase(plan, "P5")["effect_accounting"]
    assert accounting["primary_population"] == (
        "cue_conflict_trap_with_baseline_valid_designated_lure"
    )
    assert accounting["primary_numerator"] == "designated_lure_to_valid_correct_after_intervention"
    assert accounting["primary_denominator"] == (
        "baseline_valid_designated_lure_in_the_primary_population"
    )
    assert {"all_baseline_wrong_to_correct", "baseline_correct_to_wrong_damage",
            "clean_preservation_and_flips", "counterfactual_cf_preservation_and_flips",
            "censored_or_missing_intervention_outputs"} <= set(accounting["report_separately"])
    assert accounting["clean_and_cf_pooled_into_primary_trap_denominator"] is False
    assert accounting["all_wrong_recovery_is_designated_lure_recovery"] is False
    assert accounting["censored_intervention_output_is_zero_effect"] is False

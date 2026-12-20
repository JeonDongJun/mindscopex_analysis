"""Pure metadata preflight for a fixed, type-specific transfer experiment.

This does not open archives, attest tensor bytes, run a model, or prove that a
semantic lineage really is a distinct operation. Callers must first obtain a
fresh FULL/native audit and must adjudicate the authored lineage labels. These
are paired residual directions, not J-Lens-guided directions or causal features.
"""

from __future__ import annotations

import re
from collections import Counter


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _correct(row):
    return row.get("valid_complete_answer") is True and row.get("answer_label") == "correct"


def _mapped(row, lookup):
    cid = row.get("case_id")
    _require(cid in lookup, "Observation_case_ID_missing_from_frozen_cohort")
    case = lookup[cid]
    fields = (
        "pair_id", "split", "condition", "semantic_lineage", "primary_type",
        "question", "correct_answer", "lure_answer",
    )
    _require(
        all(row.get(key) == case.get(key) for key in fields),
        "Observation_must_match_exact_source_case_metadata",
    )
    return case


def derive_eligible_protocol(parent, cases):
    """Return readiness without selecting favorable VALID outputs or changing input.

    Only the parent's eligible pairs qualify, and their completed greedy ON and
    OFF trap-error/clean-correct evidence is independently cross-checked here.
    Two numbers or wordings of one lineage never count as two mechanisms. OTHER
    errors remain eligible for exploratory error repair but are never relabelled
    as designated lure errors. SAE work additionally needs a nonempty frozen bank.
    """
    if isinstance(cases, dict):
        cases = cases.get("cases")
    _require(isinstance(cases, list) and bool(cases), "Nonempty_frozen_case_list_required")
    _require(isinstance(parent, dict), "Completed_parent_metadata_required")
    _require(
        parent.get("complete") is True
        and parent.get("FINAL_TEST_opened") is False
        and parent.get("stage") == "complete",
        "Completed_development_parent_without_FINAL_required",
    )
    proof = parent.get("native_proof", {})
    _require(
        proof.get("whole_weight_continuity_passed") is True
        and proof.get("head_dtype") == "torch.bfloat16"
        and proof.get("quantization_applied") is False,
        "Completed_native_BF16_parent_metadata_required",
    )
    _require(
        _sha(parent.get("dataset_sha256"))
        and _sha(parent.get("job_source_sha256"))
        and bool(parent.get("source_run_name"))
        and bool(parent.get("model_id")),
        "Parent_dataset_worker_and_source_run_provenance_required",
    )
    lookup = {}
    for case in cases:
        _require(isinstance(case, dict), "Typed_source_cases_required")
        cid = case.get("case_id")
        _require(isinstance(cid, str) and cid and cid not in lookup, "Unique_case_IDs_required")
        _require(case.get("split") in {"DISC", "VALID"}, "Only_DISC_and_VALID_allowed")
        _require(
            all(isinstance(case.get(k), str) and case[k] for k in (
                "pair_id", "semantic_lineage", "primary_type", "condition",
                "question", "correct_answer", "lure_answer",
            )),
            "Source_case_mechanism_type_and_answer_mapping_required",
        )
        lookup[cid] = case
    _require(parent.get("n_cases") == len(cases), "Exact_parent_cohort_size_required")
    behavior = parent.get("behavior", [])
    _require(isinstance(behavior, list), "Typed_parent_behavior_required")
    baseline = {}
    for row in behavior:
        case = _mapped(row, lookup)
        cid = case["case_id"]
        _require(cid not in baseline, "Unique_OFF_observations_required")
        policy = row.get("effective_generation_policy", {})
        _require(
            row.get("enable_thinking") is False and policy.get("do_sample") is False,
            "Original_greedy_OFF_observation_required",
        )
        baseline[cid] = row
    _require(set(baseline) == set(lookup), "Whole_parent_OFF_inventory_required")
    completed_on = set()
    for row in parent.get("reasoning", []):
        case = _mapped(row, lookup)
        _require(
            case["split"] == "DISC" and case["condition"] == "trap",
            "ON_qualification_must_not_use_VALID_or_clean",
        )
        policy = row.get("effective_generation_policy", {})
        _require(
            row.get("enable_thinking") is True and policy.get("do_sample") is False,
            "Actual_greedy_ON_observation_required",
        )
        if (
            _correct(row) and row.get("hit_max_tokens") is False
            and row.get("thinking_protocol_ok") is True
        ):
            completed_on.add(case["case_id"])
    grouped = {case["primary_type"]: [] for case in cases}
    seen_pair_ids = set()
    for pair in parent.get("eligible_pairs", []):
        trap = lookup.get(pair.get("trap"))
        clean = lookup.get(pair.get("clean"))
        _require(trap is not None and clean is not None, "Pair_case_IDs_must_exist_in_source")
        _require(
            trap["split"] == clean["split"] == "DISC"
            and trap["condition"] == "trap" and clean["condition"] == "clean"
            and trap.get("feature_selection_allowed") is True
            and clean.get("feature_selection_allowed") is True,
            "Only_feature_allowed_DISC_trap_clean_pairs_may_fit",
        )
        _require(
            trap["pair_id"] == clean["pair_id"] == pair.get("pair_id")
            and trap["semantic_lineage"] == clean["semantic_lineage"] == pair.get("family")
            and trap["primary_type"] == clean["primary_type"] == pair.get("primary_type")
            and trap["correct_answer"] == clean["correct_answer"],
            "Pair_family_type_gold_and_semantic_unit_must_match_source",
        )
        _require(pair["pair_id"] not in seen_pair_ids, "One_fit_pair_per_semantic_unit_required")
        seen_pair_ids.add(pair["pair_id"])
        tr, cr = baseline[trap["case_id"]], baseline[clean["case_id"]]
        _require(
            tr.get("valid_complete_answer") is True and not _correct(tr) and _correct(cr),
            "Fit_requires_actual_OFF_trap_error_and_clean_correct",
        )
        _require(
            pair.get("completed_ON_solvability_verified") is True
            and trap["case_id"] in completed_on,
            "Fit_pair_requires_actual_completed_correct_ON_evidence",
        )
        stratum = "designated_lure" if tr.get("answer_label") == "lure" else "OTHER"
        _require(pair.get("error_stratum") == stratum, "Lure_and_OTHER_strata_must_match_OFF")
        grouped[trap["primary_type"]].append((pair, stratum))
    by_type = {}
    for name, rows in sorted(grouped.items()):
        train = sorted({pair["family"] for pair, _ in rows})
        valid = [c for c in cases if c["split"] == "VALID" and c["primary_type"] == name]
        _require(
            not set(train).intersection(c["semantic_lineage"] for c in valid),
            "Fit_family_must_not_leak_into_same_type_heldout_VALID",
        )
        ordinary = [c for c in valid if c["condition"] == "ordinary"]
        core = [c for c in valid if c["condition"] != "ordinary"]
        counts = Counter(stratum for _, stratum in rows)
        ready = len(train) >= 2 and bool(core)
        lure_families = sorted({p["family"] for p, s in rows if s == "designated_lure"})
        by_type[name] = {
            "fit_pair_count": len(rows), "train_families": train,
            "train_family_count": len(train),
            "fit_pair_ids": [p["pair_id"] for p, _ in rows],
            "designated_lure_pair_count": counts["designated_lure"],
            "OTHER_pair_count": counts["OTHER"],
            "designated_lure_train_families": lure_families,
            "designated_lure_two_family_fit": len(lure_families) >= 2,
            "VALID_case_ids": [c["case_id"] for c in core],
            "VALID_families": sorted({c["semantic_lineage"] for c in core}),
            "VALID_core_count": len(core),
            "ordinary_case_ids": [c["case_id"] for c in ordinary],
            "ordinary_count": len(ordinary),
            "ordinary_families": sorted({c["semantic_lineage"] for c in ordinary}),
            "direction_ready": ready,
            "candidate_phases": ["direction_transfer"] if ready else [],
            "feature_scan_requires_nonempty_frozen_candidate_bank": True,
            "interpretation": "mixed_error_repair_exploratory"
            if counts["OTHER"] else "designated_lure_fit_not_causal_feature_proof",
        }
    return {
        "schema_version": 1, "model_id": parent["model_id"],
        "dataset_sha256": parent["dataset_sha256"],
        "by_type": by_type,
        "ready_types": [k for k, v in by_type.items() if v["direction_ready"]],
        "external_FULL_native_audit_still_required": True,
        "distinct_mechanisms_are_authored_metadata_not_independently_proven": True,
        "JLens_guided_steering": False, "causal_feature_proven": False,
        "VALID_outputs_used_for_selection": False,
    }


def estimate_generation_workload(
    *, layers=2, heldout_families=2, validation_cases_per_family=12,
    random_directions=3, identity_calls=None, recapture_calls=0,
):
    """Count planned generation calls, not runtime or independent observations.

    Defaults: 2 layers x 2 heldout groups x 12 cases x 4 arms = 192 edits,
    plus at most 48 identity calls. Zero BF16 edits can make random controls
    unavailable; these are planned upper counts, not claimed completed trials.
    """
    for value in (layers, heldout_families, validation_cases_per_family,
                  random_directions, recapture_calls):
        _require(type(value) is int and value >= 0, "Nonnegative_integer_workload_required")
    cases = heldout_families * validation_cases_per_family
    fixed = layers * cases
    if identity_calls is None:
        identity_calls = fixed
    _require(type(identity_calls) is int and identity_calls >= 0,
             "Nonnegative_integer_identity_workload_required")
    random = fixed * random_directions
    return {
        "fixed_candidate_calls": fixed, "random_direction_calls": random,
        "intervention_calls": fixed + random, "identity_calls": identity_calls,
        "prefill_recapture_calls": recapture_calls,
        "total_planned_calls": fixed + random + identity_calls + recapture_calls,
        "independent_greedy_repeat_count": 0,
        "runtime_estimated": False,
    }

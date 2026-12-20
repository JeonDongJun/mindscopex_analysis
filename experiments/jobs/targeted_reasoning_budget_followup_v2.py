"""Separate ON8192 for the exact recovered typepilot V1 source; originals unchanged."""

from __future__ import annotations

import argparse
import copy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_reasoning_budget_followup as frozen  # noqa: E402

JOB = "targeted_reasoning_budget_followup_v2"
PREFIX = "targeted_20261007_typepilot_on8192_v2_"
ROLE = "recovered_typepilot_DISC_truncation_conditioned_ON8192_followup"
FAMILY_PROTOCOL = "original_semantic_family_preserved_scorer_family_is_primary_type_v1"
SOURCE_BUDGET = frozen.SOURCE_BUDGET
FOLLOWUP_BUDGET = frozen.FOLLOWUP_BUDGET
MAX_CASES = frozen.MAX_CASES
policy = frozen.policy
prefix_comparison = frozen.prefix_comparison
followup_outcome = frozen.followup_outcome
LIMIT = frozen.LIMIT + (
    " Exact typepilot96v2 semantic family metadata remains authoritative; the native "
    "numeric scorer uses primary_type as family. The source workflow's family-metadata "
    "audit failure is preserved separately from fresh scientific FULL recovery. "
    "At most eight prospectively eligible DISC inputs per model are selected in "
    "lexicographic case-ID order; no CF/heldout or completed-correct ON is extended. "
    "The new ON8192 first-head input and logits must match actual ON4096 evidence."
    " This V2 only covers complete trap/clean pairs within each supplied FULL source "
    "chunk. Cross-chunk pairs are not assessed; this is not exhaustive whole96 "
    "eligibility, even if three source chunks are supplied."
)


def validate_asset(asset):
    from scripts import audit_targeted_typepilot_family_recovery_20261007 as recovery

    cases = frozen.validate_asset(asset)
    if (
        asset.get("evaluation_role") != ROLE
        or asset.get("source_dataset_sha256") != recovery.ASSET_SHA
        or asset.get("family_projection_protocol") != FAMILY_PROTOCOL
        or asset.get("source_loading_protocol") != "targeted_common_immutable_snapshot"
        or asset.get("combine_with_full96_accuracy_allowed") is not False
        or asset.get("source_results_modified") is not False
        or asset.get("CF_heldout_used_for_selection") is not False
        or asset.get("eligibility_coverage") != "source_local_complete_DISC_pairs_only"
        or asset.get("whole96_eligibility_complete") is not False
    ):
        raise ValueError("Exact_recovered_typepilot_DISC_only_source_required")
    for case in cases:
        if (
            type(case.get("family")) is not str
            or not case["family"]
            or case.get("source_evidence", {}).get("source_dataset_sha256") != recovery.ASSET_SHA
            or case.get("source_evidence", {}).get("family_collision_recovery", {}).get("id")
            != recovery.RECOVERY_ID
        ):
            raise ValueError(
                "Authoritative_source_semantic_family_and_fresh_recovery_proof_required"
            )
        for row in (
            case["source_trap_OFF64"],
            case["source_clean_OFF64"],
            case["source_trap_ON4096"],
        ):
            if type(row.get("family")) is not str or row["family"] != case["primary_type"]:
                raise ValueError("Frozen_V1_source_scorer_family_must_equal_primary_type")
    return cases


def validate_config(config, cohort):
    if config["run"]["job"] != JOB or not config["run"]["name"].startswith(PREFIX):
        raise ValueError("Separate_new_V2_budget_job_identity_required")
    view = copy.deepcopy(config)
    view["run"]["job"] = frozen.JOB
    # Only JOB identity is projected; the original numeric/native policy gate is unchanged.
    return frozen.validate_config(view, cohort)


def generate_case(model, processor, case, model_id):
    row, state = frozen.generate_case(model, processor, case, model_id)
    old = case["source_trap_ON4096"]
    if row.get("family") != case["primary_type"] or not frozen.native.typed_equal(
        row.get("first_head_logits"), old.get("first_head_logits")
    ):
        raise ValueError("Actual_native_scorer_family_or_original_ON_first_head_logits_changed")
    row.update(
        semantic_family=case["family"],
        evaluation_role=ROLE,
        family_projection_protocol=FAMILY_PROTOCOL,
        source_original_workflow_status=case["source_evidence"]["original_workflow"]["status"],
    )
    return row, state


def summary(rows, cases, complete=False):
    value = frozen.summary(rows, cases, complete)
    value.update(
        job=JOB,
        evaluation_role=ROLE,
        interpretation_limit=LIMIT,
        family_projection_protocol=FAMILY_PROTOCOL,
        eligibility_coverage="source_local_complete_DISC_pairs_only",
        whole96_eligibility_complete=False,
    )
    return value


def isolated_function(function, bindings):
    """A new function namespace with the SAME code; never mutate frozen globals."""
    namespace = {**function.__globals__, **bindings}
    return types.FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )


def run(config_path, output_root):
    from scripts import prepare_targeted_reasoning_budget_followup_v2_20261007 as builder

    config = frozen.load_toml(config_path)
    builder.load_inputs(config, root=ROOT)
    isolated_function(
        frozen.run,
        {
            "ROOT": ROOT,
            "validate_asset": validate_asset,
            "validate_config": validate_config,
            "generate_case": generate_case,
            "summary": summary,
        },
    )(config_path, output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)

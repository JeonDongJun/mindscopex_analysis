"""Fresh ON8192 on the same six Opus inputs in all four pinned Qwen models."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_reasoning_budget_followup as frozen  # noqa: E402

JOB = "targeted_opus_common_budget_20261007"
PREFIX = "targeted_20261007_opus_common_on8192_"
ROLE = "fixed_common_six_inputs_separate_ON8192_development_followup"
FAMILIES = ("precedence_chain_vs_parallel_crews", "directional_debt_netting")
CASE_IDS = tuple(
    sorted(
        f"opus1007_{kind}_{family}__{condition}"
        for kind, family in zip(("premise", "role"), FAMILIES, strict=True)
        for condition in ("trap", "clean", "counterfactual")
    )
)
SOURCE_BUDGET, FOLLOWUP_BUDGET = 4096, 8192
LIMIT = (
    "Fixed six inputs selected from existing ON4096 truncations before any fresh "
    "results; identical trap/clean/CF inputs in all four models. ON8192 is a "
    "separate development condition, never pooled into original45 accuracy. "
    "OFF64 rows are reused evidence, not regenerated. Truncated sources require "
    "all4096 generated IDs to match; EOS-complete sources require the entire "
    "fresh generated sequence to equal the old sequence. Any mismatch is "
    "non-comparable, not a recovery. No SAE, intervention, or repeated attempts."
)


def isolated_function(function, bindings):
    return types.FunctionType(
        function.__code__,
        {**function.__globals__, **bindings},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


def policy():
    return {
        **frozen.native.policy(True),
        "max_new_tokens": FOLLOWUP_BUDGET,
        "separate_condition": "ON8192_fixed_common_six_inputs",
    }


def source_kind(original):
    ids, eos = original.get("generated_token_ids"), original.get("eos_token_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or not isinstance(eos, list)
        or not eos
        or any(type(t) is not int for t in ids + eos)
        or len(ids) > SOURCE_BUDGET
        or any(t in eos for t in ids[:-1])
    ):
        raise ValueError("Original_actual_ON4096_token_inventory_required")
    ended = ids[-1] in eos
    if (
        original.get("hit_max_tokens") is True
        and original.get("ended_with_eos") is False
        and not ended
        and len(ids) == SOURCE_BUDGET
    ):
        return "truncated"
    if original.get("hit_max_tokens") is False and original.get("ended_with_eos") is True and ended:
        return "EOS_complete"
    raise ValueError("Original_truncated_or_EOS_complete_condition_required")


def prefix_comparison(generated, original):
    kind = source_kind(original)
    expected = original["generated_token_ids"]
    compared = generated[:SOURCE_BUDGET] if kind == "truncated" else generated
    match = compared == expected
    mismatch = next(
        (i for i, (a, b) in enumerate(zip(compared, expected, strict=False)) if a != b),
        None,
    )
    if mismatch is None and len(compared) != len(expected):
        mismatch = min(len(compared), len(expected))
    return {
        "comparison_kind": "first4096_ids" if kind == "truncated" else "whole_output_ids",
        "source_kind": kind,
        "source_prefix_tokens": len(expected),
        "compared_tokens": len(compared),
        "first_mismatch_index": mismatch,
        "prefix_bit_exact": match,
        "full_output_bit_exact": match if kind == "EOS_complete" else None,
        "original_prefix_sha256": frozen.common.digest(json.dumps(expected).encode()),
        "new_prefix_sha256": frozen.common.digest(json.dumps(compared).encode()),
    }


def followup_outcome(row):
    if row["prefix_comparison"]["prefix_bit_exact"] is not True:
        return "output_mismatch_not_comparable"
    if row["prefix_comparison"]["source_kind"] == "EOS_complete":
        return "unchanged_EOS_complete_control"
    if row["hit_max_tokens"]:
        return "still_truncated"
    if not row["valid_complete_answer"]:
        return "invalid_protocol_or_format"
    return "recovered_correct" if row["answer_label"] == "correct" else "completed_wrong"


def label_comparison(row, original):
    return {
        "source_ON4096_label": original["answer_label"],
        "fresh_ON8192_label": row["answer_label"],
        "label_unchanged": row["answer_label"] == original["answer_label"],
        "output_comparable": row["prefix_comparison"]["prefix_bit_exact"],
    }


def validate_asset(asset):
    from scripts.recover_opus_behavior_family_audit_20261007 import DATASET_SHA256

    cases = asset.get("cases")
    if (
        not isinstance(cases, list)
        or [c.get("case_id") for c in cases] != list(CASE_IDS)
        or asset.get("evaluation_role") != ROLE
        or asset.get("source_dataset_sha256") != DATASET_SHA256
        or asset.get("source_budget") != SOURCE_BUDGET
        or asset.get("followup_budget") != FOLLOWUP_BUDGET
        or asset.get("source_model_revision") != asset.get("model_manifest", {}).get("revision")
        or asset.get("source_loading_protocol") != "targeted_common_immutable_snapshot"
        or asset.get("source_results_modified") is not False
        or asset.get("combine_with_original45_accuracy_allowed") is not False
        or asset.get("new_OFF_generations") != 0
    ):
        raise ValueError("Exact_fixed_common_six_original_Opus_inputs_required")
    for case in cases:
        if case.get("family") != case.get("template_id") or case["template_id"] not in FAMILIES:
            raise ValueError("Original_semantic_family_required")
        for mode, key in ((False, "source_OFF64"), (True, "source_ON4096")):
            row = case[key]
            if (
                row.get("case_id") != case["case_id"]
                or row.get("condition") != case["condition"]
                or row.get("model_id") != asset["model_manifest"]["id"]
                or row.get("enable_thinking") is not mode
                or row.get("family") != case["primary_type"]
                or row.get("prompt") != case["prompt"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or row.get("generation_calls") != 1
                or row.get("generation_reused_noop") is not False
                or not frozen.native.typed_equal(
                    row.get("effective_generation_policy"), frozen.native.policy(mode)
                )
                or not re.fullmatch(r"[0-9a-f]{64}", row.get("first_head_input_sha256", ""))
            ):
                raise ValueError("Exact_source_OFF_ON_model_case_and_native_policy_required")
        source_kind(case["source_ON4096"])
    return cases


def validate_config(config, cohort):
    if config["run"]["name"] != cohort["run_name"] or not config["run"]["name"].startswith(PREFIX):
        raise ValueError("Separate_fixed_common_budget_identity_required")
    return isolated_function(frozen.validate_config, {"JOB": JOB})(config, cohort)


def generate_case(model, processor, case, model_id):
    compatibility = {
        **copy.deepcopy(case),
        "source_trap_ON4096": case["source_ON4096"],
        "source_trap_OFF64": case["source_OFF64"],
    }
    row, state = isolated_function(
        frozen.generate_case,
        {
            "policy": policy,
            "prefix_comparison": prefix_comparison,
            "followup_outcome": followup_outcome,
        },
    )(model, processor, compatibility, model_id)
    original = case["source_ON4096"]
    if not frozen.native.typed_equal(row["first_head_logits"], original["first_head_logits"]):
        raise ValueError("Original_ON4096_first_head_logits_changed")
    row.update(
        condition=case["condition"],
        semantic_family=case["family"],
        evaluation_role=ROLE,
        source_condition="ON4096_" + source_kind(original),
        label_comparison=label_comparison(row, original),
        source_OFF_reused_not_regenerated=True,
        generation_reused_noop=False,
        use_cache=True,
        first_head_input_capture_count=1,
    )
    return row, state


def summary(rows, cases, complete=False):
    return {
        "job": JOB,
        "evaluation_role": ROLE,
        "n_cases": len(cases),
        "n_baselines": len(rows),
        "n_responses": 0,
        "all_conditions_complete": complete,
        "source_budget": SOURCE_BUDGET,
        "followup_budget": FOLLOWUP_BUDGET,
        "outcomes": dict(Counter(r["followup_outcome"] for r in rows)),
        "source_kinds": dict(Counter(r["prefix_comparison"]["source_kind"] for r in rows)),
        "prefix_bit_exact_cases": sum(r["prefix_comparison"]["prefix_bit_exact"] for r in rows),
        "labels_by_condition": {
            condition: dict(Counter(r["answer_label"] for r in rows if r["condition"] == condition))
            for condition in ("trap", "clean", "counterfactual")
        },
        "generation_seconds": sum(r["elapsed_seconds"] for r in rows),
        "source_results_modified": False,
        "combine_with_original45_accuracy_allowed": False,
        "new_OFF_generations": 0,
        "interpretation_limit": LIMIT,
    }


def runtime_json(path, value):
    if Path(path).name == "runtime.json":
        value = {**value}
        value.pop("full4096_generated_prefix_comparison_required", None)
        value.update(
            evaluation_role=ROLE,
            actual_source_length_output_comparison_required=True,
            completed_sources_require_whole_output_match=True,
            new_OFF_generations=0,
        )
    return frozen.write_json(path, value)


def run(config_path, output_root):
    from scripts import prepare_opus_common_budget_20261007 as builder

    builder.load_inputs(frozen.load_toml(config_path), root=ROOT)
    isolated_function(
        frozen.run,
        {
            "ROOT": ROOT,
            "validate_asset": validate_asset,
            "validate_config": validate_config,
            "generate_case": generate_case,
            "summary": summary,
            "policy": policy,
            "write_json": runtime_json,
        },
    )(config_path, output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_root)

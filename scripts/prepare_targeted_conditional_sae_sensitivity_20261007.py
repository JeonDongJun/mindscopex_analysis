"""Pure route diagnostic proposal and strict native cached FULL audit; no GPU/queue writes."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_conditional_sae_sensitivity as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import (  # noqa: E402
    prepare_targeted_type_bank_generic_causal_budget_v3_20261007 as budget,
)
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_conditional_sae_sensitivity.py"
SCRIPT_PATH = "scripts/prepare_targeted_conditional_sae_sensitivity_20261007.py"
CORE_PATH = "src/mindscopex_analysis/native_conditional_jacobian.py"
REFERENCE_CONFIG = (
    "experiments/configs/research_20261007_targeted_type_bank_generic_causal_budget_v3_"
    "L55_ffae82b67706_c01.toml"
)
PINNED = {
    budget.JOB_PATH: "f16437e30bac391c36b29130e92d96e7b9f0a748e21a5d3777a61b17049dfcf1",
    budget.SCRIPT_PATH: "d1fe79853ff532f18ca79c700c8a982f1e8b90d926d07c60244551fbb5d36d82",
}
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            CORE_PATH,
            "src/mindscopex_analysis/native_local_jacobian.py",
            "scripts/prepare_targeted_whole_clean_residual_patch_20261007.py",
            *budget.SOURCE_CLOSURE,
        )
    )
)
REQUIRED = (
    "artifact_manifest.json",
    "config_snapshot.json",
    "original_cohort.json",
    "case_metadata.json",
    "baselines.json",
    "responses.json",
    "runtime.json",
    "model_proof.json",
    "diagnostic.json",
    "summary.json",
    "progress.json",
)
STATUS = "verified_FULL_native_cached_conditional_second_digit_sensitivity"
encoded, digest = budget.encoded, budget.digest


def verify_frozen_support(root=ROOT):
    budget.verify_frozen_support(root)
    for path, sha in PINNED.items():
        if digest((Path(root) / path).read_bytes()) != sha:
            raise ValueError("Frozen_budget_source_support_changed")


def reference(*, root=ROOT, plan=None, state=None, fresh=True):
    root = Path(root).resolve()
    verify_frozen_support(root)
    raw = (root / REFERENCE_CONFIG).read_bytes()
    config = tomllib.loads(raw.decode())
    asset, anchors = budget.load_inputs(config, root=root)
    budget.verify_scanner_link(asset, anchors, root=root)
    if fresh:
        cases, off, h0s, heads = budget.source_cases(asset, root=root, plan=plan, state=state)
        report, _, _ = budget.base_builder.read_scanner_bundle(
            asset["scanner_provenance"]["scanner_directory"], root=root
        )
        bundle = next(b for b in report["bundles"] if b["bundle_id"] == asset["bundle_id"])
        budget.fresh_composite(bundle, root=root, plan=plan, state=state)
        cid = science.CASE_ID
        if (
            not typed_equal(cases[cid], next(c for c in asset["cases"] if c["case_id"] == cid))
            or not typed_equal(off[cid], asset["source_OFF_rows"][cid])
            or not torch.equal(h0s[cid], anchors["h0_by_case"][cid])
            or not torch.equal(heads[cid], anchors["head_input_by_case"][cid])
        ):
            raise ValueError("Original_FULL_route_OFF_source_changed")
    receipt = {
        "config_path": REFERENCE_CONFIG,
        "config_sha256": digest(raw),
        "asset_path": config["provenance"]["cohort_path"],
        "asset_sha256": config["provenance"]["cohort_sha256"],
        "anchor_path": config["provenance"]["anchor_path"],
        "anchor_sha256": config["provenance"]["anchor_sha256"],
    }
    return config, asset, anchors, receipt


def validate_inputs(asset, anchors, *, root=ROOT):
    if set(anchors) != {
        "reference_anchors",
        "feature_ids",
        "decoder_vectors",
        "anchor",
        "first_head_input",
    }:
        raise ValueError("Exact_conditional_anchor_inventory_required")
    ref = asset["reference_asset"]
    budget.validate_asset_anchors(ref, anchors["reference_anchors"], root=root)
    case = next(c for c in ref["cases"] if c["case_id"] == science.CASE_ID)
    banks = [b for b in ref["banks"] if b["requested_widths"] == [24]]
    if len(banks) != 1 or len(banks[0]["feature_ids"]) != 24:
        raise ValueError("One_frozen_24_feature_DISC_bank_required")
    ids = banks[0]["feature_ids"]
    old = anchors["reference_anchors"]
    positions = {fid: i for i, fid in enumerate(old["feature_ids"].tolist())}
    columns = old["decoder_vectors"][:, [positions[fid] for fid in ids]].contiguous()
    if (
        asset.get("evaluation_role") != science.ROLE
        or not typed_equal(asset["cases"], [case])
        or case["condition"] != "trap"
        or case["split"] != "discovery"
        or case["correct_answer"] != "10"
        or ref["source_OFF_rows"][science.CASE_ID]["answer"] != "13"
        or ref["source_named_weight_snapshot"] is not None
        or asset.get("historical_named_snapshot_claimed") is not False
        or not typed_equal(asset.get("steps"), list(science.core.STEPS))
        or not typed_equal(asset.get("feature_bank"), banks[0])
        or anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or not torch.equal(anchors["decoder_vectors"], columns)
        or tensor_digest(columns) != asset["decoder_sha256"]
        or not torch.equal(anchors["anchor"], old["h0_by_case"][science.CASE_ID])
        or not torch.equal(anchors["first_head_input"], old["head_input_by_case"][science.CASE_ID])
    ):
        raise ValueError("Exact_original_OFF_L55_K24_conditional_input_required")
    return True


def audit_probe_protocol(value, anchor, *, n_heads, vocabulary_size):
    """Measured tensors and fixed-prefix protocol, independently of JSON status flags."""
    if (
        len(value.get("heads", [])) != n_heads
        or not torch.equal(value.get("state"), anchor)
        or value["actual"].dtype != torch.bfloat16
        or value["actual"].shape != anchor.shape
        or not torch.isfinite(value["actual"]).all()
    ):
        raise ValueError("Exact_native_probe_state_and_head_count_required")
    for head in value["heads"]:
        if (
            set(head) != {"input", "logits"}
            or head["input"].dtype != torch.bfloat16
            or head["input"].shape != anchor.shape
            or head["logits"].dtype != torch.bfloat16
            or head["logits"].shape != (vocabulary_size,)
            or any(not torch.isfinite(t).all() for t in head.values())
        ):
            raise ValueError("Actual_native_BF16_full_head_geometry_required")
    expected_score = float(
        value["heads"][1]["logits"][18].float() - value["heads"][1]["logits"][15].float()
    )
    if (
        not typed_equal(value.get("score"), expected_score)
        or not typed_equal(value.get("teacherforced_common_prefix"), [16])
        or value.get("unmodified_native_cache_graph") is not True
    ):
        raise ValueError("Measured_conditional_second_digit_protocol_required")


def audit_counters(result, probes):
    if any(
        result.get(key) is not True
        for key in ("identity_passed", "source_replay_passed", "finite_difference_available")
    ):
        raise ValueError("Actual_identity_source_and_all_fixed_finite_slots_required")
    if not typed_equal(result.get("baseline_generation_calls"), 1):
        raise ValueError("One_actual_source_generation_required")
    attempts = result["attempts"]
    if len(attempts) != 96 or any(
        row.get("status") not in {"completed", "aliased"} for row in attempts
    ):
        raise ValueError("All_96_fixed_completed_or_physical_alias_slots_required")
    actual_count = sum(row["status"] == "completed" for row in attempts)
    gradient_forwards = result.get("gradient_forward_invocations")
    backwards = result.get("backward_attempts")
    if (
        type(gradient_forwards) is not int
        or gradient_forwards not in {1, 2}
        or type(backwards) is not int
        or backwards not in {0, 1}
        or not typed_equal(
            result.get("native_forward_invocations"), 6 + gradient_forwards + 2 * actual_count
        )
    ):
        raise ValueError("Exact_actual_native_forward_and_backward_attempt_counts_required")
    if result["gradient_available"] is True:
        if (
            result.get("gradient_status") != "available_native_cached_two_step"
            or gradient_forwards != 2
            or backwards != 1
            or "gradient_failure" in result
            or "gradient" not in probes
        ):
            raise ValueError("Only_actual_native_two_step_backward_is_a_gradient")
    elif (
        result["gradient_available"] is not False
        or result.get("gradient_status") != "unavailable_native_cached_two_step_autograd"
        or "gradient" in probes
        or not result.get("gradient_failure")
        or any(key in result for key in ("gradient_sha256", "feature_derivatives"))
    ):
        raise ValueError("Unavailable_native_backward_must_not_claim_derivatives")


def audit_forward_receipts(result, baseline):
    receipts, classes = result.get("forward_kwargs_receipts"), result.get("cache_classes")
    if (
        not isinstance(receipts, list)
        or len(receipts) != 3
        or not isinstance(classes, list)
        or len(classes) != 3
        or not all(isinstance(row, dict) and row.get("use_cache") is True for row in receipts)
        or any("past_key_values" in row for row in receipts[1:])
        or classes[1] != classes[2]
        or not isinstance(classes[1], str)
        or not classes[1].startswith("transformers.")
    ):
        raise ValueError("Unmodified_actual_cached_native_forward_receipts_required")
    for row, ids in zip(receipts, [baseline["prompt_token_ids"], [16], [18]], strict=True):
        descriptor = row.get("input_ids", {})
        tensor = torch.tensor([ids], dtype=torch.long)
        if (
            descriptor.get("kind") != "tensor"
            or descriptor.get("dtype") != "torch.int64"
            or descriptor.get("shape") != list(tensor.shape)
            or descriptor.get("sha256") != tensor_digest(tensor)
        ):
            raise ValueError("Exact_actual_prompt_common_prefix_and_observed_second_token_required")
    if not typed_equal(
        result.get("endpoint"),
        {"prefix": [16], "wrong_second": 18, "correct_second": 15, "observed_EOS": 248046},
    ):
        raise ValueError("Prespecified_not_wholeanswer_endpoint_required")


def audit_first_head(logits, baseline):
    row = baseline["first_head_logits"]
    correct, lure = row["correct_first_token_id"], row["lure_first_token_id"]
    a, b, maximum = float(logits[correct]), float(logits[lure]), logits.max()
    expected = {
        "correct_first_token_id": correct,
        "lure_first_token_id": lure,
        "correct_first_logit": a,
        "lure_first_logit": b,
        "lure_minus_correct_first_logit": b - a,
        "global_max_logit": float(maximum),
        "global_argmax_token_id": int(logits.argmax()),
        "global_argmax_tie_count": int((logits == maximum).sum()),
        "target_first_tokens_tied": a == b,
        "correct_first_is_global_max": bool(logits[correct] == maximum),
        "lure_first_is_global_max": bool(logits[lure] == maximum),
        "head_logits_dtype": str(logits.dtype),
        "capture_count": 1,
    }
    if not typed_equal(row, expected):
        raise ValueError("Source_first_head_summary_must_equal_measured_full_native_head")


def config_for(asset, ap, raw, tp, anchor_raw):
    config = json.loads(json.dumps(asset["reference_config"]))
    config["run"] = {"name": asset["run_name"], "job": science.JOB}
    config["probe"].update(cohort_path=ap, anchor_path=tp, n_cases=1)
    config["causal"] = {
        "stage": "cached_conditional_second_digit",
        "layer_zero_based": 55,
        "steps": list(science.core.STEPS),
        "finite_probe_slots": 96,
        "teacherforced_prefix": [16],
        "source_budget_qualification": 8192,
        "whole_answer_probability": False,
        "full_prefix_alternative": False,
    }
    config["provenance"] = {
        "cohort_path": ap,
        "cohort_sha256": digest(raw),
        "anchor_path": tp,
        "anchor_sha256": digest(anchor_raw),
        "job_source_path": JOB_PATH,
        "job_source_sha256": asset["source_code_sha256"][JOB_PATH],
        "builder_source_path": SCRIPT_PATH,
        "builder_source_sha256": asset["source_code_sha256"][SCRIPT_PATH],
        "feature_selection_allowed": False,
        "independent_final_test": False,
    }
    return config


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    verify_frozen_support(root)
    p = config["provenance"]
    raw, anchor_raw = (root / p["cohort_path"]).read_bytes(), (root / p["anchor_path"]).read_bytes()
    if digest(raw) != p["cohort_sha256"] or digest(anchor_raw) != p["anchor_sha256"]:
        raise ValueError("Frozen_conditional_input_bytes_changed")
    asset, anchors = json.loads(raw), torch.load(io.BytesIO(anchor_raw), weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], anchor_raw)
    ):
        raise ValueError("Exact_native_OFF64_conditional_recipe_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Exact_conditional_source_closure_required")
    for path, sha in asset["source_code_sha256"].items():
        if digest((root / path).read_bytes()) != sha:
            raise ValueError("Frozen_conditional_code_changed")
    validate_inputs(asset, anchors, root=root)
    return asset, anchors


def verify_sources(asset, anchors, *, root=ROOT, plan=None, state=None):
    config, actual, original, receipt = reference(root=root, plan=plan, state=state)
    if (
        not typed_equal(actual, asset["reference_asset"])
        or not typed_equal(config, asset["reference_config"])
        or not typed_equal(receipt, asset["reference_receipt"])
        or not tensor_tree_equal(original, anchors["reference_anchors"])
    ):
        raise ValueError("Fresh_FULL_original_OFF_budget_authority_changed")
    return True


def verify_baseline(row, captured, h0, asset, anchors):
    source = asset["reference_asset"]["source_OFF_rows"][science.CASE_ID]
    science.support.base.verify_baseline(
        row,
        {"h0": h0, "head_input": captured["head_input"]},
        source,
        anchors["anchor"],
        anchors["first_head_input"],
    )
    if not typed_equal(row["first_head_logits"], source["first_head_logits"]):
        raise ValueError("Original_native_first_head_summary_changed")
    return True


def build_inputs(*, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    config, ref, old, receipt = reference(root=root, plan=plan, state=state)
    case = next(c for c in ref["cases"] if c["case_id"] == science.CASE_ID)
    bank = next(b for b in ref["banks"] if b["requested_widths"] == [24])
    ids = bank["feature_ids"]
    positions = {fid: i for i, fid in enumerate(old["feature_ids"].tolist())}
    columns = old["decoder_vectors"][:, [positions[fid] for fid in ids]].contiguous()
    asset = {
        "schema_version": 1,
        "evaluation_role": science.ROLE,
        "cases": [case],
        "reference_asset": ref,
        "reference_config": config,
        "reference_receipt": receipt,
        "feature_bank": bank,
        "decoder_sha256": tensor_digest(columns),
        "steps": list(science.core.STEPS),
        "historical_named_snapshot_claimed": False,
        "source_code_sha256": {p: digest((root / p).read_bytes()) for p in SOURCE_CLOSURE},
    }
    asset["run_name"] = science.PREFIX + digest(encoded(asset))[:12]
    anchors = {
        "reference_anchors": old,
        "feature_ids": torch.tensor(ids),
        "decoder_vectors": columns,
        "anchor": old["h0_by_case"][science.CASE_ID],
        "first_head_input": old["head_input_by_case"][science.CASE_ID],
    }
    validate_inputs(asset, anchors, root=root)
    ap, tp = ("experiments/assets/" + asset["run_name"] + suffix for suffix in (".json", ".pt"))
    raw, buffer = encoded(asset), io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    if (root / tp).exists():
        prior = (root / tp).read_bytes()
        if not tensor_tree_equal(torch.load(io.BytesIO(prior), weights_only=True), anchors):
            raise ValueError("Existing_conditional_anchors_are_frozen")
        anchor_raw = prior
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    cfg = config_for(asset, ap, raw, tp, anchor_raw)
    files = {ap: raw, tp: anchor_raw, cp: render_toml(cfg).encode()}
    entry = job(asset["run_name"], cp, science.LIMIT, timeout=3600)
    entry.update(
        expected_unique_inputs=1,
        expected_finite_probe_slots=96,
        min_remaining_seconds=1200,
        max_attempts=1,
        evaluation_role=science.ROLE,
        source_full_preconditions_validated_at_prepare=True,
        analysis=[
            {
                "argv": [
                    budget.frozen.base_builder.NATIVE_PYTHON,
                    SCRIPT_PATH,
                    "--analyze-run",
                    "{run_dir}",
                    "--queue",
                    budget.frozen.base_builder.AUDIT_QUEUE,
                    "--state",
                    budget.frozen.base_builder.AUDIT_STATE,
                ],
                "timeout_seconds": 900,
            }
        ],
    )
    return files, [entry], {"status": "pure_proposal_only", "GPU_calls": 0, "queue_writes": 0}


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = budget.planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    verify_sources(asset, anchors, root=root, plan=plan, state=state)
    from scripts.prepare_targeted_whole_clean_residual_patch_20261007 import verify_source_zip

    verify_source_zip(run, config, asset, root=root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("job") != science.JOB
        or manifest.get("run_name") != asset["run_name"]
        or not typed_equal(manifest.get("job_returncode"), 0)
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_completed_native_conditional_job_required")
    for name, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
        ("responses.json", []),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Archived_conditional_recipe_changed")
    saved = torch.load(run / "artifacts/source_anchors.pt", weights_only=True, map_location="cpu")
    if not tensor_tree_equal(saved, anchors):
        raise ValueError("Archived_source_anchors_changed")
    probes = torch.load(run / "artifacts/probe_tensors.pt", weights_only=True, map_location="cpu")
    result, runtime = values["diagnostic.json"], values["runtime.json"]
    if len(values["baselines.json"]) != 1:
        raise ValueError("Exactly_one_actual_native_baseline_generation_required")
    baseline = values["baselines.json"][0]
    bridge = probes["native_baseline_bridge"]
    verify_baseline(
        baseline, {"head_input": bridge["heads"][0]["input"]}, bridge["state"], asset, anchors
    )
    # Family metadata are preserved in the asset and projected only in numeric scoring.
    expected_case = budget.execution_case(asset["cases"][0], baseline)
    expected_case["evaluation_role"] = science.ROLE
    audit_row(
        baseline,
        expected_case,
        config,
        {"head_input": bridge["heads"][0]["input"], "residuals": {}},
        {science.CASE_ID + "::OFF": baseline["prompt_token_ids"]},
    )
    if not typed_equal(baseline["generated_token_ids"], [16, 18, 248046]):
        raise ValueError("Exact_native_observed13_EOS_required")
    audit_forward_receipts(result, baseline)
    vocabulary_size = bridge["heads"][0]["logits"].numel()
    audit_probe_protocol(bridge, anchors["anchor"], n_heads=3, vocabulary_size=vocabulary_size)
    audit_first_head(bridge["heads"][0]["logits"], baseline)
    if vocabulary_size <= 248046 or [int(h["logits"].argmax()) for h in bridge["heads"]] != [
        16,
        18,
        248046,
    ]:
        raise ValueError("Actual_native_observed13_then_EOS_head_argmax_required")
    if (
        len(bridge["heads"]) != 3
        or not torch.equal(bridge["state"], anchors["anchor"])
        or not torch.equal(bridge["actual"], anchors["anchor"])
        or bridge["score"]
        != float(
            bridge["heads"][1]["logits"][18].float() - bridge["heads"][1]["logits"][15].float()
        )
    ):
        raise ValueError("Actual_native_conditional_bridge_changed")
    science.core.require_exact(probes["identity_three_step"], bridge)
    audit_probe_protocol(
        probes["identity_three_step"], anchors["anchor"], n_heads=3, vocabulary_size=vocabulary_size
    )
    if not typed_equal(probes["identity_three_step"].get("forward_calls"), 3):
        raise ValueError("Actual_three_forward_identity_required")
    prefix = {
        **probes["identity_three_step"],
        "heads": probes["identity_three_step"]["heads"][:2],
        "forward_calls": 0,
    }
    if not tensor_tree_equal(prefix, probes["identity_two_step_view"]):
        raise ValueError("Two_step_view_must_derive_from_actual_identity")
    gradient = None
    if result["gradient_available"] is True:
        measured = probes["gradient"]
        science.core.require_exact(measured, prefix)
        audit_probe_protocol(
            measured, anchors["anchor"], n_heads=2, vocabulary_size=vocabulary_size
        )
        if not typed_equal(measured.get("forward_calls"), 2):
            raise ValueError("Actual_cached_two_step_gradient_required")
        gradient = measured["gradient"]
        if (
            gradient.dtype != torch.float32
            or gradient.shape != anchors["anchor"].shape
            or not torch.isfinite(gradient).all()
            or tensor_digest(gradient) != result["gradient_sha256"]
        ):
            raise ValueError("Actual_conditional_gradient_tensor_changed")
        expected = science.core.records(
            gradient,
            anchors["decoder_vectors"],
            anchors["feature_ids"].tolist(),
            science.sparse_mapping(
                asset["reference_asset"]["source_fit_encodings"][science.CASE_ID]
            ),
        )
        if not typed_equal(result["feature_derivatives"], expected):
            raise ValueError("Frozen_decoder_local_projection_changed")
    elif (
        result["gradient_available"] is not False
        or result.get("gradient_status") != "unavailable_native_cached_two_step_autograd"
        or "gradient" in probes
        or not result.get("gradient_failure")
    ):
        raise ValueError("Unavailable_gradient_must_remain_explicit")
    attempts, finite, expected_slots = result["attempts"], result["finite_records"], []
    for index, fid in enumerate(anchors["feature_ids"].tolist()):
        direction = anchors["decoder_vectors"][:, index]
        for step in science.core.STEPS:
            pair = {}
            for sign in (1, -1):
                name = f"fid{fid}_s{step}_{'plus' if sign == 1 else 'minus'}"
                expected_slots.append(name)
                value = probes[name]
                audit_probe_protocol(
                    value, anchors["anchor"], n_heads=2, vocabulary_size=vocabulary_size
                )
                item = attempts[len(expected_slots) - 1]
                physical = (anchors["anchor"].float() + sign * step * direction).bfloat16()
                if (
                    item["name"] != name
                    or not typed_equal(item["feature_id"], fid)
                    or not typed_equal(item["step"], step)
                    or not typed_equal(item["sign"], sign)
                    or not torch.equal(value["state"], anchors["anchor"])
                    or not torch.equal(value["actual"], physical)
                    or item["actual_post_sha256"] != tensor_digest(physical)
                    or item["actual_edit_l2"]
                    != float((physical.float() - anchors["anchor"].float()).double().norm())
                ):
                    raise ValueError("Fixed_feature_finite_direction_or_physical_post_changed")
                if item["status"] == "aliased":
                    source = item["alias_of"]
                    if source not in ["identity_two_step_view", *expected_slots[:-1]]:
                        raise ValueError("Alias_must_reference_preceding_actual_physical_probe")
                    old = probes[source]
                    if old.get("alias_of") is not None or not torch.equal(old["actual"], physical):
                        raise ValueError(
                            "Alias_must_reference_actual_identical_post_not_alias_chain"
                        )
                    if not tensor_tree_equal(
                        value, {**old, "forward_calls": 0, "alias_of": source}
                    ):
                        raise ValueError("Alias_conditional_logits_or_head_changed")
                elif (
                    item["status"] != "completed"
                    or not typed_equal(value.get("forward_calls"), 2)
                    or item.get("alias_of") is not None
                    or value.get("alias_of") is not None
                ):
                    raise ValueError("One_actual_two_step_call_per_nonaliased_probe_required")
                if len(value["heads"]) != 2 or value["score"] != float(
                    value["heads"][1]["logits"][18].float()
                    - value["heads"][1]["logits"][15].float()
                ):
                    raise ValueError("Actual_divergent_second_head_score_changed")
                pair[sign] = value
            expected = {
                "feature_id": fid,
                **science.core.finite_record(
                    anchors["anchor"], direction, step, pair[1], pair[-1], bridge["score"], gradient
                ),
            }
            if not typed_equal(finite[len(expected_slots) // 2 - 1], expected):
                raise ValueError("Actual_finite_or_gradient_sign_recount_changed")
    if (
        len(attempts) != 96
        or len(finite) != 48
        or set(probes)
        != {
            "native_baseline_bridge",
            "identity_three_step",
            "identity_two_step_view",
            *expected_slots,
            *(["gradient"] if gradient is not None else []),
        }
    ):
        raise ValueError("Exact_native_conditional_probe_inventory_required")
    audit_counters(result, probes)
    budget.base_builder.verify_source_model(values["model_proof.json"], asset["reference_asset"])
    initial = runtime["loaded_initial_weight_snapshot"]
    if (
        not typed_equal(runtime.get("final_weight_snapshot"), initial)
        or initial.get("head_dtype") != "torch.bfloat16"
        or not typed_equal(runtime.get("restoration", {}).get("snapshot"), initial)
        or runtime.get("restoration", {}).get("passed") is not True
        or runtime.get("failure") is not None
        or runtime.get("historical_named_snapshot_claimed") is not False
        or runtime.get("head_precision_cross_performed") is not False
        or runtime.get("source_named_weight_snapshot_available") is not False
        or runtime.get("fresh_named_weights_continuity_scope")
        != "this_run_initial_to_final_not_historical"
        or runtime.get("source_model_regime_key")
        != asset["reference_asset"]["source_model_regime"]["key"]
        or not typed_equal(runtime.get("model_proof"), values["model_proof.json"])
    ):
        raise ValueError("Native_new_named_weight_continuity_and_restoration_required")
    summary = science.evaluate(
        result, runtime, complete=values["progress.json"].get("stage") == "complete"
    )
    if (
        summary["diagnostic_protocol_gate"] is not True
        or not typed_equal(summary, values["summary.json"])
        or not typed_equal(values["progress.json"].get("completed"), 96)
        or not typed_equal(values["progress.json"].get("total"), 96)
        or not typed_equal(receipt.get("baseline_rows"), 1)
        or not typed_equal(receipt.get("intervention_rows"), 0)
    ):
        raise ValueError("Actual_complete_conditional_FULL_counts_required")
    marker = rf"^DONE native conditional sensitivity: gradient={summary['gradient_available']}; "
    marker += rf"96 finite slots; {summary['aliased_finite_probe_slots']} aliases$"
    if re.search(marker, (run / "artifacts/job.log").read_text(encoding="utf8"), re.M) is None:
        raise ValueError("Genuine_conditional_DONE_required")
    return {
        **summary,
        "status": STATUS,
        "run_name": asset["run_name"],
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        run = args.audit_run or args.analyze_run
        proof = audit_run(run, plan=plan, state=state)
        if args.analyze_run:
            save_fixed(run / "analysis.json", encoded(proof))
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, status = build_inputs(plan=plan, state=state)
    proposal = "experiments/plans/" + science.PREFIX + digest(encoded(jobs))[:12] + ".json"
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {
                **status,
                "prepared": args.prepare,
                "proposal_path": proposal,
                "files": list(files),
                "jobs": jobs,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

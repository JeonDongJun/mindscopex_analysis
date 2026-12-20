"""Read-only corrected FULL auditor for the frozen 20261007 local Jacobian.

Only the CPU artifact adapter is corrected: explicit JSON inventory, the actual
three-value verifier return contract and manifest member name key. Frozen model
runner, derivative kernel, recipe/source pins and all scientific gates remain
unchanged. No GPU retry, state/queue rewrite or invented completion marker.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from scripts import prepare_targeted_sae_local_jacobian_20261007 as frozen  # noqa: E402

science = frozen.science
source = frozen.source
planner = frozen.planner
scanner = frozen.scanner
local = frozen.local
REQUIRED = frozen.REQUIRED
load_inputs = frozen.load_inputs
verify_full_bundle = frozen.verify_full_bundle
tensor_tree_equal = frozen.tensor_tree_equal
tensor_digest = frozen.tensor_digest
typed_equal = frozen.typed_equal


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root)
    run = planner.repository_run(run_dir, root)
    values, hashes, receipt = verify_full_bundle(
        run, required=tuple(name for name in REQUIRED if name.endswith(".json"))
    )
    manifest = values["artifact_manifest.json"]
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if config["run"]["job"] != science.JOB:
        raise ValueError("Actual_local_Jacobian_job_required")
    asset, anchors = load_inputs(config, root=root)
    if (
        manifest.get("job") != science.JOB
        or manifest.get("run_name") != config["run"]["name"]
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
    ):
        raise ValueError("Actual_complete_local_Jacobian_manifest_identity_required")
    inventory = {r["name"]: r for r in manifest["files"]}
    if set(REQUIRED) - (inventory.keys() | {"artifact_manifest.json"}):
        raise ValueError("Complete_local_Jacobian_artifact_inventory_required")
    for name, entry in inventory.items():
        if scanner.file_sha(run / "artifacts" / name) != entry["sha256"]:
            raise ValueError("Every_local_Jacobian_member_SHA_required")
    values = {
        name: json.loads((run / "artifacts" / name).read_bytes())
        for name in REQUIRED
        if name.endswith(".json")
    }
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if archive.read(path) != (root / path).read_bytes():
                raise ValueError("Actual_submitted_local_Jacobian_source_changed")
    original_cases, original_rows, h0s, _ = source.source_cases(
        asset, root=root, plan=plan, state=state
    )
    if not tensor_tree_equal(
        torch.load(run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True),
        anchors,
    ):
        raise ValueError("Actual_local_Jacobian_source_anchor_copy_changed")
    for case in asset["cases"]:
        cid = case["case_id"]
        if (
            not typed_equal(case, original_cases[cid])
            or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
            or not torch.equal(anchors["h0_by_case"][cid], h0s[cid])
        ):
            raise ValueError("Actual_original_FULL_source_case_changed")
    if not typed_equal(values["original_cohort.json"], asset) or not typed_equal(
        values["config_snapshot.json"], config
    ):
        raise ValueError("Actual_local_Jacobian_recipe_changed")
    runtime = values["runtime.json"]
    source.verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["initial_named_snapshot"], asset["source_named_weight_snapshot"])
        or not typed_equal(runtime["final_named_snapshot"], runtime["initial_named_snapshot"])
        or runtime["restoration"]["passed"] is not True
    ):
        raise ValueError("All_named_weights_exact_restoration_required")
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("head_precision_changed") is not False
        or runtime.get("cache_disabled_fallback") is not False
        or not typed_equal(
            runtime["restoration"].get("snapshot"), runtime["initial_named_snapshot"]
        )
    ):
        raise ValueError("No_head_precision_or_cache_fallback_allowed")
    tensors = torch.load(run / "artifacts/probe_tensors.pt", map_location="cpu", weights_only=True)
    diagnostics = values["diagnostics.json"]
    if [c["case_id"] for c in diagnostics] != [c["case_id"] for c in asset["cases"]]:
        raise ValueError("Both_local_diagnostic_inputs_must_remain_visible")
    baseline_rows = values["baselines.json"]
    if len(baseline_rows) != len(diagnostics):
        raise ValueError("One_actual_native_baseline_per_input_required")
    for case, measured, baseline in zip(asset["cases"], diagnostics, baseline_rows, strict=True):
        cid = case["case_id"]
        if measured.get("baseline_generation_calls") != 1 or baseline.get("generation_calls") != 1:
            raise ValueError("Single_native_baseline_not_reused_required")
        for field in ("prompt_token_ids", "generated_token_ids", "raw_text"):
            if not typed_equal(baseline[field], asset["source_OFF_rows"][cid][field]):
                raise ValueError("Actual_native_source_baseline_changed")
        reference = tensors[cid + ":baseline"]
        if not torch.equal(reference["state"], anchors["h0_by_case"][cid]) or not torch.equal(
            reference["actual"], anchors["h0_by_case"][cid]
        ):
            raise ValueError("Actual_native_baseline_h0_must_equal_original_source")
        if tensor_digest(reference["head_input"]) != baseline["first_head_input_sha256"]:
            raise ValueError("Actual_native_baseline_head_input_SHA_changed")
        if measured["native_forward_kwargs_receipt"].get("use_cache") is not True or measured[
            "native_forward_kwargs_receipt"
        ]["input_ids"]["sha256"] != tensor_digest(
            torch.tensor([baseline["prompt_token_ids"]], dtype=torch.long)
        ):
            raise ValueError("Original_actual_native_forward_kwargs_identity_changed")
        if measured["status"] != "local_diagnostic_available":
            if (
                not measured["status"].startswith("unavailable_")
                or measured.get("gradient_attribution_allowed") not in {None, False}
                or "attribution" in measured
            ):
                raise ValueError("Unavailable_local_gradient_cannot_claim_attribution")
            continue
        endpoint = measured["endpoint"]["endpoints"]
        if (
            endpoint["observed_wrong"]["answer"] != asset["observed_wrong_answer"]
            or endpoint["correct"]["answer"] != case["correct_answer"]
        ):
            raise ValueError("Measured_OTHER_and_gold_endpoints_required")
        wrong, correct = (
            endpoint["observed_wrong"]["first_token_id"],
            endpoint["correct"]["first_token_id"],
        )
        if wrong == correct:
            raise ValueError("First_token_collision_cannot_be_attributed")
        trap = next(c for c in asset["cases"] if c["condition"] == "trap")
        clean = next(c for c in asset["cases"] if c["condition"] == "clean")
        if (
            wrong != asset["source_OFF_rows"][trap["case_id"]]["generated_token_ids"][0]
            or correct != asset["source_OFF_rows"][clean["case_id"]]["generated_token_ids"][0]
        ):
            raise ValueError("Endpoints_must_match_observed_original_native_first_tokens")
        reference, identity, differentiated = (
            tensors[cid + ":" + name] for name in ("baseline", "identity", "gradient")
        )
        local.require_exact_reference(identity, reference)
        local.require_exact_reference(differentiated, reference)
        if not torch.equal(reference["state"], anchors["h0_by_case"][cid]) or reference[
            "score"
        ] != float(reference["logits"][wrong].float() - reference["logits"][correct].float()):
            raise ValueError("Exact_native_reference_gap_and_h0_required")
        if not typed_equal(
            measured["identity"], science.score_receipt(identity)
        ) or not typed_equal(measured["gradient"], science.score_receipt(differentiated)):
            raise ValueError("Actual_native_probe_tensor_receipts_changed")
        expected_attribution = science.gradient_attribution(
            differentiated["gradient"],
            asset["source_fit_encodings"][cid],
            asset["banks"],
            anchors["decoder_vectors"],
            anchors["feature_ids"].tolist(),
            anchors["h0_by_case"][cid],
        )
        if not typed_equal(expected_attribution, measured["attribution"]):
            raise ValueError("Actual_frozen_direction_attribution_recount_failed")
        physical = science.physical_directions(
            anchors["h0_by_case"][cid],
            asset["source_fit_encodings"][cid],
            asset["banks"],
            anchors["decoder_vectors"],
            anchors["feature_ids"].tolist(),
        )
        expected_finite = []
        for arm, direction in physical.items():
            for step in science.STEPS:
                plus, minus = (tensors[cid + f":{arm}_{sign}_{step}"] for sign in ("plus", "minus"))
                for sign, actual in ((1, plus), (-1, minus)):
                    wanted = (
                        anchors["h0_by_case"][cid].float()
                        + sign * step * direction["physical_delta"]
                    ).bfloat16()
                    if (
                        not torch.equal(actual["state"], anchors["h0_by_case"][cid])
                        or not torch.equal(actual["actual"], wanted)
                        or actual["score"]
                        != float(
                            actual["logits"][wrong].float() - actual["logits"][correct].float()
                        )
                    ):
                        raise ValueError("Measured_small_BF16_edit_or_raw_logit_gap_changed")
                expected_finite.append(
                    {
                        "arm": arm,
                        **local.finite_edit_record(
                            differentiated["gradient"],
                            anchors["h0_by_case"][cid],
                            direction["physical_delta"],
                            step,
                            plus,
                            minus,
                            reference["score"],
                        ),
                        "plus": science.score_receipt(plus),
                        "minus": science.score_receipt(minus),
                    }
                )
        if not typed_equal(expected_finite, measured["finite_edits"]):
            raise ValueError("Measured_finite_edits_recount_failed")
        if (
            measured["probe_forward_calls"] != 2 + len(physical) * 4
            or measured["backward_calls"] != 1
        ):
            raise ValueError("Bounded_one_backward_and_forward_only_probe_matrix_required")
    recounted = science.summarize(
        diagnostics,
        complete=values["progress.json"]["stage"] == "complete",
        weights=True,
        restoration=True,
    )
    if not typed_equal(recounted, values["summary.json"]) or not recounted["technical_completed"]:
        raise ValueError("Complete_local_diagnostic_recount_required")
    return {
        **recounted,
        "status": "verified_FULL_bounded_native_local_Jacobian_diagnostic",
        "run_name": config["run"]["name"],
        "archive_sha256": receipt["archive_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save-analysis", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    result = audit_run(args.run_dir, plan=plan, state=state)
    result["cpu_adapter_correction"] = {
        "frozen_original_auditor_preserved": True,
        "explicit_JSON_required": True,
        "verifier_three_tuple_contract": True,
        "manifest_member_name_key": True,
        "scientific_gates_relaxed": False,
        "model_generation_repeated": False,
    }
    if args.save_analysis:
        frozen.atomic_json(Path(args.run_dir) / "analysis_adapter_corrected.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

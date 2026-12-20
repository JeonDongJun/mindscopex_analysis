"""Fail-closed FULL audit of own-model Base-SAE transfer interventions."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402

STATUS = "verified_FULL_multisize_Base_SAE_transfer"


def modules():
    from experiments.jobs import multisize_sae_transfer_20261008 as science
    from scripts import prepare_multisize_sae_transfer_20261008 as builder

    return science, builder


def checked_run(run_dir, root):
    root = Path(root).resolve()
    raw = Path(run_dir)
    target = raw if raw.is_absolute() else root / raw
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("Regular_repository_run_required")
    run = target.resolve()
    if not run.is_relative_to(root / "results/runs") or not run.is_dir():
        raise ValueError("Explicit_repository_run_required")
    return run


def verify_upload(run, config, asset, builder, root):
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Exact_unique_uploaded_source_archive_required")
        config_path = "experiments/configs/" + config["run"]["name"] + ".toml"
        if (
            archive.namelist().count(config_path) != 1
            or archive.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Exact_uploaded_config_required")
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Exact_uploaded_science_inputs_required")
        for path, expected in asset["source_code_sha256"].items():
            if builder.digest(archive.read(path)) != expected:
                raise ValueError("Uploaded_science_source_SHA_changed")


def audit_run(run_dir, *, root=ROOT):
    science, builder = modules()
    root = Path(root).resolve()
    run = checked_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, science.REQUIRED)
    asset, cases, model_manifest, anchors = builder.load_inputs(config, root=root)
    # Every scientific and tensor check below is against archived physical data,
    # never just a controller's 'succeeded' status or a previous analysis JSON.
    verify_upload(run, config, asset, builder, root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Exact_multisize_remote_job_identity_required")
    return _audit_science(
        run,
        config,
        asset,
        cases,
        model_manifest,
        anchors,
        values,
        hashes,
        receipt,
        science,
        builder,
        root,
    )


def require_equal(actual, expected, reason):
    if not typed_equal(actual, expected):
        raise ValueError(reason)


def load_tensors(run, science):
    return {
        name: torch.load(run / "artifacts" / name, map_location="cpu", weights_only=True)
        for name in science.TENSORS
    }


def validate_physical_row(row, state, h0, post, layer, science, dimension):
    """Hash receipts supplement, rather than replace, exact physical tensor checks."""
    if set(state) != {"h0", "actual", "head_input"}:
        raise ValueError("Exact_physical_edited_state_inventory_required")
    for name in state:
        science.checked_vector(state[name], torch.bfloat16, dimension)
    if not torch.equal(state["h0"], h0) or not torch.equal(state["actual"], post):
        raise ValueError("Own_recipient_and_actual_applied_post_must_match_frozen_math")
    delta = (post.float() - h0.float()).contiguous()
    expected = {
        "layer_zero_based": layer,
        "module_path": science.native.native.BLOCK.format(layer=layer),
        "token_position": "last_actual_native_prefill_token",
        "h0_sha256": tensor_digest(h0),
        "observed_post_sha256": tensor_digest(post),
        "actual_delta_sha256": tensor_digest(delta),
        "actual_edit_l2": science.physical_norm(delta),
        "prefill_capture_count": 1,
        "applied_prefill_capture_count": 1,
    }
    for key, value in expected.items():
        require_equal(row.get(key), value, "Actual_own_site_physical_receipt_changed")


def expected_alias(parent, attempt, geometry, scope, role):
    result = copy.deepcopy(parent)
    result.update(
        generation_calls=0,
        generation_reused_noop=True,
        alias_of_condition_key=parent["condition_key"],
        alias_reason="exact_same_case_same_layer_BF16_post_already_actually_generated",
        arm=attempt["arm"],
        alpha=attempt["alpha"],
        condition_key=attempt["key"],
        layer_zero_based=attempt["layer_zero_based"],
        control_geometry=geometry,
        evaluation_role=role,
        scope=scope,
    )
    return result


def _audit_science(
    run,
    config,
    asset,
    cases,
    model_manifest,
    anchors,
    values,
    hashes,
    receipt,
    science,
    builder,
    root,
):
    builder.source.native.startup.validate_startup_receipt(values["startup_validation.json"])
    for name, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", cases),
        ("model_manifest.json", model_manifest),
    ):
        require_equal(values[name], expected, "Actual_frozen_run_inputs_changed")
    evidence, source_cases, source_rows, source_heads, source_proof, snapshot, source_model = (
        builder.read_source(asset["model_key"], root=root)
    )
    for actual, expected in (
        (asset["source_evidence"], evidence),
        (cases, source_cases),
        (anchors["baseline_rows"], source_rows),
        (asset["source_model_regime"]["model_proof"], source_proof),
        (anchors["named_weight_snapshot"], snapshot),
        (model_manifest, source_model),
    ):
        require_equal(actual, expected, "Fresh_original_FULL_source_recheck_changed")
    if not tensor_tree_equal(anchors["head_inputs"], source_heads):
        raise ValueError("Sealed_source_head_tensors_changed")
    tensors = load_tensors(run, science)
    if not tensor_tree_equal(tensors["source_anchors.pt"], anchors):
        raise ValueError("Uploaded_actual_source_anchor_tensors_changed")

    sites, dimension = asset["sites"], model_manifest["hidden_size"]
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.planned_attempts(cases, sites)
    if len(attempts) != len(expected_attempts) or len(attempts) != 3400:
        raise ValueError("Exact_full3400_condition_matrix_required")
    for actual, expected in zip(attempts, expected_attempts, strict=True):
        for key in ("case_id", "layer_zero_based", "arm", "alpha", "key"):
            require_equal(actual.get(key), expected.get(key), "Prespecified_attempt_order_changed")
        if actual.get("status") not in {"completed", "aliased", "unavailable"}:
            raise ValueError("Every_condition_must_have_terminal_status")
    lookup = {row["condition_key"]: row for row in rows}
    available = {a["key"] for a in attempts if a["status"] != "unavailable"}
    if (
        len(lookup) != len(rows)
        or set(lookup) != available
        or list(lookup) != [a["key"] for a in attempts if a["status"] != "unavailable"]
    ):
        raise ValueError("Unique_ordered_actual_and_alias_response_inventory_required")
    baselines = {row["case_id"]: row for row in rows if row["arm"] == "baseline"}
    require_equal(values["baselines.json"], list(baselines.values()), "Baseline_partition_changed")
    require_equal(
        values["responses.json"],
        [r for r in rows if r["arm"] != "baseline"],
        "Intervention_partition_changed",
    )
    cache, edited, frozen = (
        tensors[name] for name in ("prefill_states.pt", "edited_states.pt", "frozen_posts.pt")
    )
    cids = {case["case_id"] for case in cases}
    if set(cache) != cids or set(baselines) != cids:
        raise ValueError("Exactly100_fresh_baseline_states_required")
    edit_keys = available - {science.condition_key(cid) for cid in cids}
    if set(edited) != edit_keys or set(frozen) != edit_keys:
        raise ValueError("Exact_available_edited_and_frozen_tensor_inventory_required")
    if set(values["control_receipts.json"]) != {a["key"] for a in attempts[100:]}:
        raise ValueError("Every_available_and_unavailable_geometry_receipt_required")
    case_map = {c["case_id"]: {**c, "evaluation_role": science.ROLE} for c in cases}
    prompt_map = {cid + "::OFF": row["prompt_token_ids"] for cid, row in source_rows.items()}
    for cid, row in baselines.items():
        if row.get("layer_zero_based") is not None or row.get("alpha") is not None:
            raise ValueError("Baseline_has_no_steering_site_or_strength")
        state = cache[cid]
        science.checked_vector(state["head_input"], torch.bfloat16, dimension)
        for residual in state["residuals"].values():
            science.checked_vector(residual, torch.bfloat16, dimension)
        if row.get("enable_thinking") is not False:
            raise ValueError("OFF_only_baselines_required")
        audit_row(row, case_map[cid], config, state, prompt_map)
        science.verify_replay(row, state, source_rows[cid], source_heads[cid])
    for actual in attempts[:100]:
        require_equal(actual["status"], "completed", "Baselines_must_be_actual_not_aliased")

    site_keys = {str(layer) for layer in sites}
    for name in (
        "sparse_activations.json",
        "calibration.json",
        "feature_banks.json",
        "sae_receipts.json",
    ):
        if set(values[name]) != site_keys:
            raise ValueError("Exact_own_model_three_site_scientific_inventory_required")
    if set(tensors["decoder_anchors.pt"]) != site_keys:
        raise ValueError("Exact_three_site_decoder_anchor_inventory_required")
    pairs = science.eligible_pairs(cases, baselines)
    fit_ids = {p[k] for p in pairs for k in ("trap_case_id", "clean_case_id")}
    entries = {entry["layer_zero_based"]: entry for entry in asset["sae_manifest"]["sites"]}
    computed_encodings, computed_banks, computed_gates, computed_decoders = {}, {}, {}, {}
    for layer in sites:
        key, entry = str(layer), entries[layer]
        sae, sae_receipt = builder.load_sae(entry)
        require_equal(
            values["sae_receipts.json"][key], sae_receipt, "Pinned_full_SAE_receipt_changed"
        )
        encodings, calibration = {}, {}
        for cid in cache:
            h0 = cache[cid]["residuals"][layer]
            encodings[cid] = science.canonical_encode(h0, sae, entry)
            calibration[cid] = science.calibration(h0, encodings[cid], sae)
        gate = science.calibration_gate(calibration, fit_ids)
        selected = science.select_banks(cases, baselines, encodings, entry)
        require_equal(
            values["sparse_activations.json"][key],
            encodings,
            "Canonical_own_SAE_encoding_recompute_changed",
        )
        require_equal(
            values["calibration.json"][key],
            {
                "records": calibration,
                "gate": gate,
                "application_all100_metrics_are_diagnostics_only": True,
            },
            "Fit_only_SAE_calibration_recompute_changed",
        )
        require_equal(
            values["feature_banks.json"][key],
            selected,
            "Discovery_only_frozen_feature_selection_recompute_changed",
        )
        ids = sorted({fid for bank in selected["banks"] for fid in bank["feature_ids"]})
        decoder = {fid: sae.W_dec[:, fid].clone().contiguous() for fid in ids}
        if not tensor_tree_equal(tensors["decoder_anchors.pt"][key], decoder):
            raise ValueError("Actual_official_own_SAE_decoder_columns_changed")
        computed_encodings[key], computed_banks[key] = encodings, selected
        computed_gates[key], computed_decoders[key] = gate, decoder
        del sae

    post_cache, actual_posts = {}, {}
    edit_config = copy.deepcopy(config)
    edit_config["probe"]["capture_residual_layers"] = []
    directions = science.random_directions(dimension)
    for attempt in attempts[100:]:
        cid, layer, arm, alpha = (
            attempt[k] for k in ("case_id", "layer_zero_based", "arm", "alpha")
        )
        key, condition = str(layer), attempt["key"]
        h0 = cache[cid]["residuals"][layer]
        if arm == "identity":
            post, geometry = (
                h0.clone(),
                {"available": True, "actual_l2": 0.0, "outcomes_read": False},
            )
            unavailable_reason = None
        elif not computed_gates[key]["passed"] or not computed_banks[key]["banks"]:
            unavailable_reason = (
                computed_gates[key]["reason"]
                if not computed_gates[key]["passed"]
                else "no_positive_supported_candidates"
            )
            post, geometry = (
                None,
                {"available": False, "reason": unavailable_reason, "outcomes_read": False},
            )
        else:
            signature = cid, layer, alpha
            if signature not in post_cache:
                post_cache[signature] = science.make_posts(
                    h0,
                    computed_encodings[key][cid],
                    computed_banks[key]["banks"],
                    computed_decoders[key],
                    directions,
                    alpha,
                )
            posts, geometries = post_cache[signature]
            post, geometry = posts[arm], geometries[arm]
            unavailable_reason = None if geometry["available"] else "norm_match_unavailable"
        require_equal(attempt.get("control_geometry"), geometry, "Attempt_actual_geometry_changed")
        require_equal(
            values["control_receipts.json"][condition], geometry, "Frozen_geometry_receipt_changed"
        )
        if unavailable_reason is not None:
            require_equal(
                attempt["status"], "unavailable", "Unavailable_must_not_be_reported_as_response"
            )
            require_equal(
                attempt.get("unavailable_reason"),
                unavailable_reason,
                "Explicit_unavailable_reason_changed",
            )
            continue
        if not torch.equal(frozen[condition], post):
            raise ValueError("Frozen_physical_post_does_not_match_own_SAE_math")
        row, state = lookup[condition], edited[condition]
        validate_physical_row(row, state, h0, post, layer, science, dimension)
        scope = "direct_readout_diagnostic" if layer == sites[-1] else "upstream_Base_SAE_transfer"
        for field, expected in (
            ("case_id", cid),
            ("arm", arm),
            ("alpha", alpha),
            ("control_geometry", geometry),
            ("scope", scope),
            ("evaluation_role", science.ROLE),
            ("enable_thinking", False),
        ):
            require_equal(row.get(field), expected, "Own_intervention_condition_metadata_changed")
        signature = cid, layer, tensor_digest(post)
        parent = actual_posts.get(signature) if arm != "identity" else None
        if parent is not None:
            require_equal(attempt["status"], "aliased", "Identical_physical_post_alias_required")
            require_equal(
                row,
                expected_alias(parent, attempt, geometry, scope, science.ROLE),
                "Alias_must_be_exact_same_case_site_prior_actual_generation",
            )
            if not tensor_tree_equal(state, edited[parent["condition_key"]]):
                raise ValueError("Alias_physical_state_changed")
        else:
            require_equal(
                attempt["status"], "completed", "First_physical_state_must_be_actually_generated"
            )
            if row.get("alias_of_condition_key") is not None:
                raise ValueError("Actual_generation_must_not_reference_an_alias")
            audit_row(
                row,
                case_map[cid],
                edit_config,
                {"head_input": state["head_input"], "residuals": {}},
                prompt_map,
            )
            actual_posts[signature] = row
        if arm == "identity":
            science.verify_replay(row, state, baselines[cid], cache[cid]["head_input"])

    runtime, proof = values["runtime.json"], values["model_proof.json"]
    builder.source.check_model_proof(proof, model_manifest)
    require_equal(runtime.get("model_proof"), proof, "Actual_model_proof_mismatch")
    if (
        runtime.get("SAE_loaded") is not True
        or runtime.get("source_named_weight_snapshot_matched") is not True
    ):
        raise ValueError("Actual_own_SAE_load_and_source_weights_match_required")
    # The old continuity validator is intentionally scoped to unchanged model
    # parameters, not to whether the separately loaded CPU SAE existed.
    continuity_input = copy.deepcopy(runtime)
    continuity_input["SAE_loaded"] = False
    elapsed = builder.source.check_native_continuity(continuity_input, proof)
    require_equal(
        runtime["loaded_initial_weight_snapshot"], snapshot, "Real_original_named_weights_changed"
    )
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("completed") != 3400
        or progress.get("total") != 3400
    ):
        raise ValueError("Complete_finite_native_progress_required")
    progress_elapsed = progress.get("elapsed_seconds")
    if (
        type(progress_elapsed) not in (int, float)
        or not math.isfinite(progress_elapsed)
        or progress_elapsed < elapsed
    ):
        raise ValueError("Finite_final_checkpoint_elapsed_time_required")
    summary = science.evaluate(
        rows, attempts, complete=True, identity=True, source=True, continuity=True
    )
    require_equal(
        values["summary.json"], summary, "Summary_must_equal_whole_physical_ledger_recount"
    )
    require_equal(
        progress.get("n_actual_generations"),
        summary["n_actual_generations"],
        "Actual_generation_counter_changed",
    )
    if not summary["causal_protocol_gate"]:
        raise ValueError("Complete_causal_protocol_gate_required")
    marker = (
        f"DONE multisize SAE transfer {model_manifest['id']}: "
        f"{summary['n_actual_generations']}/3400 actual; {summary['n_aliases']} aliases; "
        f"{summary['n_unavailable']} unavailable"
    )
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8"):
        raise ValueError("Exact_success_marker_required")
    projected_attempts = [{**a, "condition_key": a["key"]} for a in attempts]
    return {
        **summary,
        "status": STATUS,
        "run_name": asset["run_name"],
        "run_directory": run.relative_to(root).as_posix(),
        "model_id": model_manifest["id"],
        "model_key": asset["model_key"],
        "layers_zero_based": sites,
        "dataset_sha256": asset["dataset_sha256"],
        "file_sha256": hashes,
        "archive_sha256": receipt.get("archive_sha256"),
        "elapsed_seconds": progress_elapsed,
        "runtime_elapsed_seconds": elapsed,
        "source_named_weight_snapshot_available": True,
        "CF_or_HELD_or_numeric_used_for_fit": False,
        "exact_SAE_training_match": False,
        "feature_banks": computed_banks,
        "calibration": values["calibration.json"],
        "rows": rows,
        "attempts": projected_attempts,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--audit-run", type=Path)
    action.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    run = args.audit_run or args.analyze_run
    result = audit_run(run)
    if args.analyze_run:
        atomic_json(run / "analysis.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"rows", "attempts", "summary"}}))


if __name__ == "__main__":
    main()

"""Fresh bounded grid proposals and strict FULL audit; no GPU/SAE/queue writes."""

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

from experiments.jobs import targeted_earlier_residual_layer_grid as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import prepare_targeted_whole_clean_residual_patch_20261007 as frozen  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner, encoded = frozen.planner, frozen.encoded
JOB_PATH = "experiments/jobs/targeted_earlier_residual_layer_grid.py"
SCRIPT_PATH = "scripts/prepare_targeted_earlier_residual_layer_grid_20261007.py"
PINNED = {
    frozen.JOB_PATH: "f76073a2125ef504413c327d582a84fd3f52a0c545d9a415ac4b6853d2338519",
    frozen.SCRIPT_PATH: "7ab897e1faa19e85051807842b78698eb0f8338ea3e002a81846445158459aeb",
}
REFERENCES = {
    47: (
        "results/runs/20261007-031205_research_20261007_whole_clean_residual_patch_L47_113b46eff2c5"
    ),
    55: (
        "results/runs/20261007-031837_research_20261007_whole_clean_residual_patch_L55_56e4fc395688"
    ),
    63: (
        "results/runs/20261007-032229_research_20261007_whole_clean_residual_patch_L63_c493fa7f0f4c"
    ),
}
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *frozen.SOURCE_CLOSURE)))
REQUIRED = frozen.REQUIRED
TENSORS = (
    "source_anchors",
    "baseline_states",
    "head_inputs",
    "captured_states",
    "applied_states",
    "frozen_posts",
)
ANCHOR_KEYS = {"historical_h0_by_case", "head_input_by_case", "RD_directions"}


def verify_frozen_support(root=ROOT):
    for path, sha in PINNED.items():
        if planner.digest((Path(root) / path).read_bytes()) != sha:
            raise ValueError("Completed_whole_patch_sources_must_stay_frozen")


def read_sources(*, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    verify_frozen_support(root)
    original, cases, bridge_rows, heads, bridge = frozen.read_bridge(
        root=root, plan=plan, state=state
    )
    records, historic = [], {c["case_id"]: {} for c in cases}
    for layer, path in REFERENCES.items():
        run = planner.repository_run(path, root)
        proof = frozen.audit_run(run, root=root, plan=plan, state=state)
        if (
            proof["status"] != "verified_FULL_native_whole_clean_last_token_patch"
            or proof["layer_zero_based"] != layer
        ):
            raise ValueError("Every_completed_site_actual_FULL_scientific_proof_required")
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
        asset, anchors = frozen.load_inputs(config, root=root)
        if (
            not typed_equal(asset["cases"], cases)
            or not typed_equal(asset["source_runs"], original["source_runs"])
            or not typed_equal(
                asset["source_named_weight_snapshot"], original["source_named_weight_snapshot"]
            )
            or not typed_equal(asset["source_model_regime"], original["source_model_regime"])
        ):
            raise ValueError("One_same_pair_and_model_regime_for_all_completed_references_required")
        for case in cases:
            cid = case["case_id"]
            historic[cid][layer] = anchors["h0_by_case"][cid].clone()
            if not torch.equal(anchors["head_input_by_case"][cid], heads[cid]):
                raise ValueError("All_completed_site_unedited_heads_must_match_measured_bridge")
        records.append(
            {
                "run_directory": path,
                "run_name": asset["run_name"],
                "archive_sha256": proof["archive_sha256"],
                "FULL_artifact_sha256": proof["artifact_file_sha256"],
                "scientific_proof_sha256": planner.digest(encoded(proof)),
                "layer_zero_based": layer,
                "new_generation_calls": 0,
                "source_config_sha256": planner.digest((run / "config.toml").read_bytes()),
                "source_zip_sha256": planner.digest((run / "source.zip").read_bytes()),
            }
        )
    return original, cases, bridge_rows, heads, bridge, historic, records


def validate_asset_anchors(asset, anchors):
    frozen.verify_pair(asset["cases"])
    ids = {c["case_id"] for c in asset["cases"]}
    donors = {cid: next(other for other in ids if other != cid) for cid in ids}
    if (
        asset.get("evaluation_role") != science.ROLE
        or asset.get("layers_zero_based") != list(science.LAYERS)
        or any(type(x) is not int for x in asset["layers_zero_based"])
        or asset.get("completed_reference_sites") != list(science.HISTORICAL)
        or any(type(x) is not int for x in asset["completed_reference_sites"])
        or type(asset.get("alpha")) is not float
        or asset["alpha"] != 1.0
        or asset.get("SAE_loaded") is not False
        or asset.get("feature_selection_allowed") is not False
        or asset.get("source_named_weight_snapshot") is None
        or not typed_equal(asset.get("donor_case_ids"), donors)
        or set(anchors) != ANCHOR_KEYS
        or set(anchors["historical_h0_by_case"]) != ids
        or set(anchors["head_input_by_case"]) != ids
        or set(asset["source_OFF_rows"]) != ids
        or set(asset["measured_bridge_OFF_rows"]) != ids
        or not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions())
    ):
        raise ValueError("Exact_fixed_grid_source_and_anchor_inventory_required")
    for cid in ids:
        historic = anchors["historical_h0_by_case"][cid]
        if set(historic) != set(science.HISTORICAL) or any(type(x) is not int for x in historic):
            raise ValueError("Only_original_three_historical_sites_are_preknown")
        for layer, vector in historic.items():
            science.base.checked_vector(vector, torch.bfloat16)
            if tensor_digest(vector) != asset["historical_h0_sha256"][cid][str(layer)]:
                raise ValueError("Historical_source_state_hash_changed")
        head = science.base.checked_vector(anchors["head_input_by_case"][cid], torch.bfloat16)
        if tensor_digest(head) != asset["measured_head_sha256"][cid]:
            raise ValueError("Native_source_head_anchor_changed")


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    # Only a fresh configuration is projected; the frozen function/module is never edited.
    config = frozen.config_for(
        {**asset, "layer_zero_based": 55}, asset_path, raw, anchor_path, anchor_raw
    )
    config["run"]["job"] = science.JOB
    config["probe"].pop("layer_zero_based")
    config["probe"]["layers_zero_based"] = list(science.LAYERS)
    config["causal"] = {
        "alpha": 1.0,
        "stage": "earlier_paired_residual_grid",
        "max_unique_inputs": 2,
        "maximum_condition_slots": 62,
        "SAE_loaded": False,
        "shared_baseline_generations": 2,
        "completed_site_regeneration_calls": 0,
        "intervention_scope": "one_layer_final_prompt_token_only",
        "alpha_search_allowed": False,
    }
    for label, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][label + "_path"] = path
        config["provenance"][label + "_sha256"] = asset["source_code_sha256"][path]
    return config


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    verify_frozen_support(root)
    provenance = config["provenance"]
    raw = (root / provenance["cohort_path"]).read_bytes()
    anchor_raw = (root / provenance["anchor_path"]).read_bytes()
    if (
        planner.digest(raw) != provenance["cohort_sha256"]
        or planner.digest(anchor_raw) != provenance["anchor_sha256"]
    ):
        raise ValueError("Frozen_grid_input_bytes_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(
        config,
        config_for(asset, provenance["cohort_path"], raw, provenance["anchor_path"], anchor_raw),
    ):
        raise ValueError("Exact_native_OFF64_fixed_grid_recipe_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Exact_source_code_closure_inventory_required")
    for path, sha in asset["source_code_sha256"].items():
        if planner.digest((root / path).read_bytes()) != sha:
            raise ValueError("Grid_frozen_source_closure_changed")
    validate_asset_anchors(asset, anchors)
    return asset, anchors


def verify_shared_baseline(row, captured, asset, anchors):
    cid = row["case_id"]
    if set(captured["states"]) != set(science.CAPTURE) or any(
        type(x) is not int for x in captured["states"]
    ):
        raise ValueError("All_nine_actual_baseline_sites_required")
    for vector in captured["states"].values():
        science.base.checked_vector(vector, torch.bfloat16)
    science.base.checked_vector(captured["head_input"], torch.bfloat16)
    for layer in science.HISTORICAL:
        science.base.verify_baseline(
            row,
            {"h0": captured["states"][layer]},
            asset["source_OFF_rows"][cid],
            anchors["historical_h0_by_case"][cid][layer],
        )
    frozen.verify_measured_head(row, captured, asset, anchors)


def verify_sources(asset, anchors, *, root=ROOT, plan=None, state=None):
    original, cases, rows, heads, bridge, historic, records = read_sources(
        root=root, plan=plan, state=state
    )
    if (
        not typed_equal(asset["cases"], cases)
        or not typed_equal(asset["source_OFF_rows"], rows)
        or not typed_equal(asset["measured_bridge_OFF_rows"], rows)
        or not typed_equal(asset["measured_head_bridge"], bridge)
        or not typed_equal(asset["completed_reference_runs"], records)
        or not typed_equal(asset["source_runs"], original["source_runs"])
        or not typed_equal(
            asset["source_named_weight_snapshot"], original["source_named_weight_snapshot"]
        )
        or not typed_equal(asset["source_model_regime"], original["source_model_regime"])
        or not typed_equal(asset["model_manifest"], original["model_manifest"])
        or not tensor_tree_equal(heads, anchors["head_input_by_case"])
        or not tensor_tree_equal(historic, anchors["historical_h0_by_case"])
    ):
        raise ValueError("Actual_completed_references_or_historical_source_changed")
    return True


def build_inputs(*, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    original, cases, rows, heads, bridge, historic, records = read_sources(
        root=root, plan=plan, state=state
    )
    ids = [c["case_id"] for c in cases]
    code = {p: planner.digest((root / p).read_bytes()) for p in SOURCE_CLOSURE}
    asset = {
        "schema_version": 1,
        "evaluation_role": science.ROLE,
        "stage": "earlier_paired_residual_grid",
        "layers_zero_based": list(science.LAYERS),
        "completed_reference_sites": list(science.HISTORICAL),
        "completed_reference_runs": records,
        "alpha": 1.0,
        "cases": cases,
        "source_runs": original["source_runs"],
        "source_named_weight_snapshot": original["source_named_weight_snapshot"],
        "source_model_regime": original["source_model_regime"],
        "model_manifest": original["model_manifest"],
        "source_OFF_rows": {cid: rows[cid] for cid in ids},
        "measured_bridge_OFF_rows": rows,
        "measured_head_bridge": bridge,
        "measured_head_sha256": {cid: tensor_digest(heads[cid]) for cid in ids},
        "historical_h0_sha256": {
            cid: {str(k): tensor_digest(v) for k, v in historic[cid].items()} for cid in ids
        },
        "donor_case_ids": {cid: next(other for other in ids if other != cid) for cid in ids},
        "encoder_algorithm": "not_used_no_SAE",
        "source_code_sha256": code,
        "SAE_loaded": False,
        "feature_selection_allowed": False,
        "independent_final_validation": False,
        "interpretation_limit": science.LIMIT,
    }
    asset["run_name"] = science.PREFIX + planner.digest(encoded(asset))[:12]
    anchors = {
        "historical_h0_by_case": historic,
        "head_input_by_case": heads,
        "RD_directions": science.base.frozen_random_directions(),
    }
    validate_asset_anchors(asset, anchors)
    ap, tp = ("experiments/assets/" + asset["run_name"] + x for x in (".json", ".pt"))
    raw = encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    if (root / tp).exists():
        prior = (root / tp).read_bytes()
        if not tensor_tree_equal(torch.load(io.BytesIO(prior), weights_only=True), anchors):
            raise ValueError("Existing_grid_anchors_are_frozen")
        anchor_raw = prior
    config = config_for(asset, ap, raw, tp, anchor_raw)
    cp = "experiments/configs/" + asset["run_name"] + ".toml"
    files = {ap: raw, tp: anchor_raw, cp: render_toml(config).encode()}
    entry = job(
        asset["run_name"],
        cp,
        science.LIMIT,
        timeout=3600,
        dependencies=[r["run_name"] for r in records],
    )
    entry.update(
        expected_unique_inputs=2,
        expected_condition_slots=62,
        expected_max_actual_generations=62,
        min_remaining_seconds=900,
        max_attempts=1,
        evaluation_role=science.ROLE,
        layers_zero_based=list(science.LAYERS),
        alpha=1.0,
        SAE_loaded=False,
        completed_site_regeneration_calls=0,
        analysis=[
            {
                "argv": [
                    frozen.old.NATIVE_PYTHON,
                    SCRIPT_PATH,
                    "--analyze-run",
                    "{run_dir}",
                    "--queue",
                    frozen.old.AUDIT_QUEUE,
                    "--state",
                    frozen.old.AUDIT_STATE,
                ],
                "timeout_seconds": 900,
            }
        ],
    )
    return (
        files,
        [entry],
        {
            "status": "pure_proposal_only",
            "max_actual_generations": 62,
            "unique_inputs": 2,
            "model_loads": 1,
            "GPU_calls": 0,
            "queue_writes": 0,
        },
    )


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    verify_sources(asset, anchors, root=root, plan=plan, state=state)
    frozen.verify_source_zip(run, config, asset, root=root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("job") != science.JOB
        or manifest.get("run_name") != asset["run_name"]
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_successful_remote_grid_job_required")
    for name, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Archived_grid_recipe_or_cases_changed")
    tensors = {
        n: torch.load(run / "artifacts" / (n + ".pt"), map_location="cpu", weights_only=True)
        for n in TENSORS
    }
    if not tensor_tree_equal(tensors["source_anchors"], anchors):
        raise ValueError("Archived_historical_source_anchors_changed")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    planned = science.planned_attempts(asset["cases"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [(a["case_id"], a["arm"]) for a in planned]:
        raise ValueError("Exact62slot_grid_matrix_required")
    for actual, expected in zip(attempts, planned, strict=True):
        for field in ("case_id", "arm", "site_arm", "layer_zero_based"):
            if not typed_equal(actual.get(field), expected.get(field)):
                raise ValueError("Typed_attempt_site_inventory_changed")
        if actual["arm"] == "shared_baseline" and actual.get("status") != "completed":
            raise ValueError("Shared_baselines_must_be_actual_completed_generations")
    lookup = {r["condition_key"]: r for r in rows}
    row_positions = {r["condition_key"]: i for i, r in enumerate(rows)}
    keys = {
        a["case_id"] + ":" + a["arm"] for a in attempts if a["status"] in {"completed", "aliased"}
    }
    ids = {c["case_id"] for c in asset["cases"]}
    cases = {c["case_id"]: c for c in asset["cases"]}
    baselines = {cid + ":shared_baseline" for cid in ids}
    sites = keys - baselines
    if (
        len(lookup) != len(rows)
        or set(lookup) != keys
        or set(tensors["baseline_states"]) != ids
        or set(tensors["head_inputs"]) != keys
        or set(tensors["captured_states"]) != sites
        or set(tensors["applied_states"]) != sites
        or set(tensors["frozen_posts"]) != set(science.LAYERS)
        or any(type(x) is not int for x in tensors["frozen_posts"])
        or set(values["control_receipts.json"]) != {str(x) for x in science.LAYERS}
    ):
        raise ValueError("Exact_row_and_tensor_inventory_required")
    for name, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "shared_baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "shared_baseline"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Shared_baseline_and_site_partitions_changed")
    for cid in ids:
        row = lookup[cid + ":shared_baseline"]
        states = tensors["baseline_states"][cid]
        verify_shared_baseline(
            row,
            {"states": states, "head_input": tensors["head_inputs"][row["condition_key"]]},
            asset,
            anchors,
        )
        expected_sha = {str(k): tensor_digest(v) for k, v in states.items()}
        if (
            not typed_equal(row.get("shared_h0_sha256"), expected_sha)
            or not typed_equal(
                row.get("shared_prefill_calls"), {str(k): 1 for k in science.CAPTURE}
            )
            or not typed_equal(row.get("shared_baseline_layers"), list(science.CAPTURE))
            or not typed_equal(row.get("generation_calls"), 1)
        ):
            raise ValueError("Two_actual_baselines_with_nine_site_proof_required")
        for layer in science.LAYERS:
            posts, geometries = science.frozen.make_posts(
                states[layer],
                tensors["baseline_states"][asset["donor_case_ids"][cid]][layer],
                anchors["RD_directions"],
                donor_case_id=asset["donor_case_ids"][cid],
            )
            if not tensor_tree_equal(posts, tensors["frozen_posts"][layer][cid]) or not typed_equal(
                geometries, values["control_receipts.json"][str(layer)][cid]
            ):
                raise ValueError("Canonical_donorcopy_or_RD3_geometry_changed")
            for arm in science.ARMS:
                key = cid + ":" + science.arm_key(layer, arm)
                attempt = next(a for a in attempts if a["case_id"] + ":" + a["arm"] == key)
                geometry = geometries[arm]
                if attempt["status"] not in (
                    {"completed", "aliased"} if geometry["available"] else {"unavailable"}
                ) or not typed_equal(attempt.get("control_geometry"), geometry):
                    raise ValueError("Actual_geometry_availability_denominator_changed")
                if not geometry["available"]:
                    continue
                site = lookup[key]
                before = tensors["captured_states"][key]
                after = tensors["applied_states"][key]
                if not torch.equal(before, states[layer]) or not torch.equal(after, posts[arm]):
                    raise ValueError("Recipient_h0_or_actual_post_changed")
                for field, expected in (
                    ("layer_zero_based", layer),
                    ("site_arm", arm),
                    ("h0_sha256", tensor_digest(before)),
                    ("observed_post_sha256", tensor_digest(after)),
                    ("actual_delta_sha256", tensor_digest(after.float() - before.float())),
                    ("actual_edit_l2", science.base.physical_norm(after.float() - before.float())),
                    ("prefill_capture_count", 1),
                    ("applied_prefill_capture_count", 1),
                    ("module_path", science.base.native.native.BLOCK.format(layer=layer)),
                    ("token_position", "last_actual_native_prefill_token"),
                    ("evaluation_role", science.ROLE),
                ):
                    if not typed_equal(site.get(field), expected):
                        raise ValueError("Typed_site_receipt_changed")
                if not typed_equal(site.get("control_geometry"), geometry):
                    raise ValueError("Native_row_geometry_changed")
                if arm == "identity":
                    if attempt["status"] != "completed" or not typed_equal(
                        site.get("generation_calls"), 1
                    ):
                        raise ValueError("Every_new_site_identity_must_have_actual_generation")
                    science.frozen.verify_identity(
                        site,
                        {"head_input": tensors["head_inputs"][key]},
                        science.baseline_view(row, states, layer),
                        tensors["head_inputs"][row["condition_key"]],
                    )
                if attempt["status"] == "aliased":
                    src = lookup.get(site.get("alias_of_condition_key"))
                    if (
                        src is None
                        or src["case_id"] != cid
                        or src["layer_zero_based"] != layer
                        or src.get("generation_calls") != 1
                        or row_positions[src["condition_key"]] >= row_positions[key]
                        or not typed_equal(site.get("generation_calls"), 0)
                        or not torch.equal(tensors["applied_states"][src["condition_key"]], after)
                        or not torch.equal(
                            tensors["head_inputs"][src["condition_key"]],
                            tensors["head_inputs"][key],
                        )
                    ):
                        raise ValueError(
                            "Alias_requires_actual_same_recipient_same_site_same_physical_head_proof"
                        )
                    for field in (
                        "raw_text",
                        "generated_token_ids",
                        "prompt_token_ids",
                        "first_head_logits",
                    ):
                        if not typed_equal(src[field], site[field]):
                            raise ValueError("Alias_native_output_evidence_changed")
                elif not typed_equal(site.get("generation_calls"), 1):
                    raise ValueError("Completed_site_requires_one_actual_generation")
    for row in rows:
        if (
            row["condition_key"] != row["case_id"] + ":" + row["arm"]
            or row.get("evaluation_role") != science.ROLE
        ):
            raise ValueError("Exact_native_row_role_and_condition_key_required")
        view = {**row, "generation_calls": 1}
        audit_row(
            view,
            {**cases[row["case_id"]], "evaluation_role": science.ROLE},
            config,
            {"head_input": tensors["head_inputs"][row["condition_key"]], "residuals": {}},
            {row["case_id"] + "::OFF": row["prompt_token_ids"]},
        )
    runtime = values["runtime.json"]
    initial = asset["source_named_weight_snapshot"]
    frozen.old.verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime.get("loaded_initial_weight_snapshot"), initial)
        or not typed_equal(runtime.get("final_weight_snapshot"), initial)
        or not typed_equal(runtime.get("restoration", {}).get("snapshot"), initial)
        or runtime.get("restoration", {}).get("passed") is not True
        or runtime.get("failure") is not None
        or runtime.get("SAE_loaded") is not False
        or runtime.get("head_precision_cross_performed") is not False
        or not typed_equal(runtime.get("model_proof"), values["model_proof.json"])
    ):
        raise ValueError("Native_whole_weights_and_restoration_required")
    summary = science.evaluate(
        rows,
        attempts,
        complete=values["progress.json"].get("stage") == "complete",
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if summary["causal_protocol_gate"] is not True or not typed_equal(
        values["summary.json"], summary
    ):
        raise ValueError("Grid_FULL_summary_recount_failed")
    if (
        not typed_equal(values["progress.json"].get("completed"), 62)
        or not typed_equal(values["progress.json"].get("total"), 62)
        or not typed_equal(receipt.get("baseline_rows"), 2)
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - 2)
    ):
        raise ValueError("Actual_grid_FULL_row_counts_changed")
    done = (
        rf"^DONE earlier residual grid: {summary['n_generated_conditions']}/62 actual; "
        rf"{summary['n_aliased_conditions']} aliases; "
        rf"{summary['n_unavailable_conditions']} unavailable$"
    )
    if re.search(done, (run / "artifacts/job.log").read_text(encoding="utf8"), re.M) is None:
        raise ValueError("Genuine_actual_grid_DONE_counts_required")
    return {
        **summary,
        "status": "verified_FULL_native_earlier_paired_residual_grid",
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
    proposal = "experiments/plans/" + science.PREFIX + planner.digest(encoded(jobs))[:12] + ".json"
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

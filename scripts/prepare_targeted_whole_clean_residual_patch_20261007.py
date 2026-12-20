"""Pure 36-call paired residual proposals and strict FULL audits; no SAE/GPU/queue writes."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_whole_clean_residual_patch as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as old  # noqa: E402
from scripts import prepare_targeted_type_bank_layer_causal_20261007 as layer  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner = old.planner
encoded = old.encoded
JOB_PATH = "experiments/jobs/targeted_whole_clean_residual_patch.py"
SCRIPT_PATH = "scripts/prepare_targeted_whole_clean_residual_patch_20261007.py"
BRIDGE_RUN = (
    "results/runs/20261007-013636_research_20261007_targeted_type_bank_layer_causal_"
    "L47_00d019ac86a4"
)
BRIDGE_ARCHIVE_SHA = "1a8f37f68001ef16908e06196d470dfb11f3c5cbd67954538d8372f6ca3a433b"
STRUCTURAL_SHA = "4d35ccc1266538711d3593b655425abd5b679c09ba4093e0dce55c772dcd519c"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            "scripts/append_targeted_multimodel_behavior_20261007.py",
            "scripts/append_greedy_strength_precision_curve_20261006.py",
            *layer.SOURCE_CLOSURE,
        )
    )
)
REQUIRED = tuple(
    name
    for name in old.REQUIRED
    if name not in {"sparse_activations.json", "sae_checkpoint_receipt.json"}
)
ANCHOR_KEYS = {"layer_zero_based", "h0_by_case", "head_input_by_case", "RD_directions"}


def verify_source_zip(run, config, asset, *, root=ROOT):
    paths = [
        *asset["source_code_sha256"],
        config["provenance"]["cohort_path"],
        config["provenance"]["anchor_path"],
    ]
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Exact_unique_source_archive_required")
        if any(
            archive.namelist().count(p) != 1 or archive.read(p) != (Path(root) / p).read_bytes()
            for p in paths
        ):
            raise ValueError("Actual_uploaded_source_closure_or_inputs_changed")
        config_path = "experiments/configs/" + asset["run_name"] + ".toml"
        if (
            archive.namelist().count(config_path) != 1
            or archive.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Actual_uploaded_original_config_bytes_changed")


def verify_pair(cases):
    if (
        len(cases) != 2
        or {c["case_id"] for c in cases} != {science.PAIR_ID + "_trap", science.PAIR_ID + "_clean"}
        or {c["condition"] for c in cases} != {"trap", "clean"}
        or any(
            c["split"] != "discovery"
            or c["pair_id"] != science.PAIR_ID
            or c["primary_type"] != "premise"
            or c["correct_answer"] != "7"
            or c["lure_answer"] != "3"
            for c in cases
        )
    ):
        raise ValueError("Exact_known_transport02_DISC_pair_required")
    questions = [c["question"].split(". ") for c in cases]
    if sorted(questions[0]) != sorted(questions[1]) or any(
        c["prompt"] != c["question"] + " Give one number only.\nAnswer:" for c in cases
    ):
        raise ValueError("Same_facts_question_only_order_changed_no_donor_answer_tokens_required")


def read_bridge(*, root=ROOT, plan=None, state=None):
    """Verify actual baseline head evidence without reloading its unrelated SAE.

    The original structural source has no per-case historical head evidence.
    The pinned completed L47 run is a separately measured, explicitly dated bridge.
    Its whole FULL member hashes and saved scientific audit are verified, and its
    baseline row/head/h0/source/whole named continuity are freshly checked here.
    """
    root = Path(root).resolve()
    run = root / BRIDGE_RUN
    config_raw, analysis_raw = (
        (run / "config.toml").read_bytes(),
        (run / "analysis.json").read_bytes(),
    )
    config, analysis = tomllib.loads(config_raw.decode()), json.loads(analysis_raw)
    values, hashes, receipt = verify_full_bundle(run, layer.REQUIRED)
    if (
        receipt["archive_sha256"] != BRIDGE_ARCHIVE_SHA
        or analysis.get("archive_sha256") != BRIDGE_ARCHIVE_SHA
        or analysis.get("status") != "verified_FULL_own_layer_native_BF16_causal_development"
        or not typed_equal(analysis.get("artifact_file_sha256"), hashes)
        or any(
            analysis.get(k) is not True
            for k in (
                "FULL_all_member_hashes_verified",
                "technical_completed",
                "causal_protocol_gate",
                "identity_passed",
                "source_replay_passed",
                "source_weight_identity_passed",
                "restoration_passed",
            )
        )
    ):
        raise ValueError("Pinned_complete_previously_audited_L47_FULL_head_bridge_required")
    asset, anchors = layer.load_inputs(config, root=root)
    if asset["layer_zero_based"] != 47 or asset["source_named_weight_snapshot"] is None:
        raise ValueError("Actual_L47_named_weight_bridge_required")
    verify_source_zip(run, config, asset, root=root)
    for filename, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[filename], expected):
            raise ValueError("Actual_bridge_recipe_or_source_cases_changed")
    all_cases, original_rows, source_h0, _ = layer.source_cases(
        asset, root=root, plan=plan, state=state
    )
    selected = [all_cases[science.PAIR_ID + "_" + c] for c in ("trap", "clean")]
    verify_pair(selected)
    runtime = values["runtime.json"]
    old.verify_source_model(values["model_proof.json"], asset)
    expected = asset["source_named_weight_snapshot"]
    if (
        not typed_equal(runtime.get("loaded_initial_weight_snapshot"), expected)
        or not typed_equal(runtime.get("final_weight_snapshot"), expected)
        or not typed_equal(runtime.get("restoration", {}).get("snapshot"), expected)
        or runtime.get("restoration", {}).get("passed") is not True
        or runtime.get("failure") is not None
        or not typed_equal(runtime.get("model_proof"), values["model_proof.json"])
        or values["progress.json"].get("stage") != "complete"
    ):
        raise ValueError("Actual_bridge_native_whole_named_continuity_and_restoration_required")
    head_tensors = torch.load(
        run / "artifacts/head_inputs.pt", weights_only=True, map_location="cpu"
    )
    pre = torch.load(run / "artifacts/captured_states.pt", weights_only=True, map_location="cpu")
    applied = torch.load(run / "artifacts/applied_states.pt", weights_only=True, map_location="cpu")
    rows = {r["case_id"]: r for r in values["baselines.json"]}
    if len(rows) != 4:
        raise ValueError("Complete_four_actual_native_bridge_baselines_required")
    for case in selected:
        cid, key = case["case_id"], case["case_id"] + ":baseline"
        if not typed_equal(case, next(c for c in asset["cases"] if c["case_id"] == cid)):
            raise ValueError("Exact_original_structural_source_metadata_required")
        head = science.base.checked_vector(head_tensors[key], torch.bfloat16)
        audit_row(
            rows[cid],
            {**case, "evaluation_role": layer.science.ROLE},
            config,
            {"head_input": head, "residuals": {}},
            {cid + "::OFF": rows[cid]["prompt_token_ids"]},
        )
        science.base.verify_baseline(
            rows[cid], {"h0": pre[key], "head_input": head}, original_rows[cid], source_h0[cid]
        )
        if not torch.equal(pre[key], applied[key]) or not torch.equal(
            pre[key], anchors["h0_by_case"][cid]
        ):
            raise ValueError("Actual_unedited_bridge_h0_source_identity_changed")
    proof = {
        "run_directory": BRIDGE_RUN,
        "archive_sha256": BRIDGE_ARCHIVE_SHA,
        "FULL_member_sha256": hashes,
        "source_zip_sha256": planner.digest((run / "source.zip").read_bytes()),
        "config_sha256": planner.digest(config_raw),
        "scientific_audit_sha256": planner.digest(analysis_raw),
        "historical_structural_case_head_available": False,
        "separately_measured_native_baseline_head_bridge": True,
        "original_intervention_audit_reloaded_SAE": False,
        "baseline_raw_tokens_h0_head_native_named_weights_freshly_verified": True,
    }
    return (
        asset,
        selected,
        {c["case_id"]: rows[c["case_id"]] for c in selected},
        {c["case_id"]: head_tensors[c["case_id"] + ":baseline"].clone() for c in selected},
        proof,
    )


def validate_asset_anchors(asset, anchors):
    science.own.checked_layer(asset.get("layer_zero_based"))
    verify_pair(asset["cases"])
    ids = {c["case_id"] for c in asset["cases"]}
    expected_donors = {cid: next(other for other in ids if other != cid) for cid in ids}
    if (
        asset.get("evaluation_role") != science.ROLE
        or type(asset.get("alpha")) is not float
        or asset["alpha"] != 1.0
        or asset.get("feature_selection_allowed") is not False
        or asset.get("SAE_loaded") is not False
        or asset.get("source_named_weight_snapshot") is None
        or not typed_equal(asset.get("donor_case_ids"), expected_donors)
        or set(anchors) != ANCHOR_KEYS
        or anchors["layer_zero_based"] != asset["layer_zero_based"]
        or set(anchors["h0_by_case"]) != ids
        or set(anchors["head_input_by_case"]) != ids
        or set(asset["source_OFF_rows"]) != ids
        or set(asset["measured_bridge_OFF_rows"]) != ids
        or not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions())
    ):
        raise ValueError("Exact_alpha1_pair_own_layer_source_and_control_inventory_required")
    for cid in ids:
        state = science.base.checked_vector(anchors["h0_by_case"][cid], torch.bfloat16)
        head = science.base.checked_vector(anchors["head_input_by_case"][cid], torch.bfloat16)
        if (
            tensor_digest(state) != asset["source_h0_sha256"][cid]
            or tensor_digest(head) != asset["measured_head_sha256"][cid]
        ):
            raise ValueError("Pinned_source_h0_or_separately_measured_head_changed")
    return True


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = old.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    config["probe"]["layer_zero_based"] = asset["layer_zero_based"]
    config["causal"] = {
        "alpha": 1.0,
        "stage": "DISC_residual_direction_diagnostic",
        "max_unique_inputs": 2,
        "maximum_condition_slots": 12,
        "SAE_loaded": False,
        "intervention_scope": "one_layer_final_prompt_token_only",
        "alpha_search_allowed": False,
    }
    for key in ("scanner_source_path", "scanner_source_sha256"):
        del config["provenance"][key]
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def load_inputs(config, *, root=ROOT):
    root, provenance = Path(root), config["provenance"]
    raw = (root / provenance["cohort_path"]).read_bytes()
    anchor_raw = (root / provenance["anchor_path"]).read_bytes()
    if (
        planner.digest(raw) != provenance["cohort_sha256"]
        or planner.digest(anchor_raw) != provenance["anchor_sha256"]
    ):
        raise ValueError("Frozen_whole_residual_inputs_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(
        config,
        config_for(asset, provenance["cohort_path"], raw, provenance["anchor_path"], anchor_raw),
    ):
        raise ValueError("Prespecified_native_OFF64_alpha1_recipe_changed")
    for path, sha in asset["source_code_sha256"].items():
        if old.scanner.file_sha(root / path) != sha:
            raise ValueError("Frozen_residual_source_closure_changed")
    validate_asset_anchors(asset, anchors)
    return asset, anchors


def verify_measured_head(row, captured, asset, anchors):
    cid = row["case_id"]
    expected = asset["measured_bridge_OFF_rows"][cid]
    for field in ("raw_text", "prompt_token_ids", "generated_token_ids", "first_head_logits"):
        if not typed_equal(row[field], expected[field]):
            raise ValueError("Separately_measured_FULL_native_baseline_head_or_output_changed")
    if not torch.equal(captured["head_input"], anchors["head_input_by_case"][cid]):
        raise ValueError("Separately_measured_FULL_native_head_input_changed")


def verify_source(asset, anchors, *, root=ROOT, plan=None, state=None):
    bridge_asset, cases, rows, heads, receipt = read_bridge(root=root, plan=plan, state=state)
    if (
        not typed_equal(cases, asset["cases"])
        or not typed_equal(receipt, asset["measured_head_bridge"])
        or not typed_equal(rows, asset["measured_bridge_OFF_rows"])
        or not tensor_tree_equal(heads, anchors["head_input_by_case"])
        or not typed_equal(bridge_asset["source_runs"], asset["source_runs"])
        or not typed_equal(
            bridge_asset["source_named_weight_snapshot"], asset["source_named_weight_snapshot"]
        )
        or not typed_equal(bridge_asset["source_model_regime"], asset["source_model_regime"])
    ):
        raise ValueError("Frozen_structural_and_measured_head_authority_changed")
    originals, off, h0, _ = layer.source_cases(asset, root=root, plan=plan, state=state)
    for case in cases:
        cid = case["case_id"]
        if (
            not typed_equal(case, originals[cid])
            or not typed_equal(off[cid], asset["source_OFF_rows"][cid])
            or not torch.equal(h0[cid], anchors["h0_by_case"][cid])
        ):
            raise ValueError("Original_own_layer_FULL_source_case_tokens_h0_changed")
    return True


def build_inputs(*, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    original, cases, bridge_rows, heads, bridge = read_bridge(root=root, plan=plan, state=state)
    if original["source_runs"][0]["dataset_sha256"] != STRUCTURAL_SHA:
        raise ValueError("Pinned_original_structural96_dataset_required")
    files, jobs = {}, []
    code_sha = {p: old.scanner.file_sha(root / p) for p in SOURCE_CLOSURE}
    for own_layer in (47, 55, 63):
        _, rows, h0, _ = layer.source_cases(
            {**original, "layer_zero_based": own_layer}, root=root, plan=plan, state=state
        )
        name = (
            science.PREFIX
            + f"L{own_layer}_"
            + planner.digest(
                encoded(
                    {
                        "bridge": bridge,
                        "source": original["source_runs"],
                        "codes": code_sha,
                        "layer": own_layer,
                        "alpha": 1.0,
                    }
                )
            )[:12]
        )
        ids = [c["case_id"] for c in cases]
        asset = {
            "schema_version": 1,
            "run_name": name,
            "evaluation_role": science.ROLE,
            "stage": "DISC_residual_direction_diagnostic",
            "encoder_algorithm": "not_used_no_SAE",
            "layer_zero_based": own_layer,
            "alpha": 1.0,
            "cases": cases,
            "donor_case_ids": {cid: next(other for other in ids if other != cid) for cid in ids},
            "source_runs": original["source_runs"],
            "source_model_regime": original["source_model_regime"],
            "source_named_weight_snapshot": original["source_named_weight_snapshot"],
            "model_manifest": original["model_manifest"],
            "source_code_sha256": code_sha,
            "source_OFF_rows": {cid: rows[cid] for cid in ids},
            "source_h0_sha256": {cid: tensor_digest(h0[cid]) for cid in ids},
            "measured_head_bridge": bridge,
            "measured_bridge_OFF_rows": bridge_rows,
            "measured_head_sha256": {cid: tensor_digest(heads[cid]) for cid in ids},
            "SAE_loaded": False,
            "feature_selection_allowed": False,
            "target_pair_selected_after_behavior": True,
            "independent_final_validation": False,
            "interpretation_limit": science.LIMIT,
        }
        anchors = {
            "layer_zero_based": own_layer,
            "h0_by_case": {cid: h0[cid] for cid in ids},
            "head_input_by_case": heads,
            "RD_directions": science.base.frozen_random_directions(),
        }
        validate_asset_anchors(asset, anchors)
        asset_path, anchor_path = (
            "experiments/assets/" + name + suffix for suffix in (".json", ".pt")
        )
        raw = encoded(asset)
        buffer = io.BytesIO()
        torch.save(anchors, buffer)
        anchor_raw = buffer.getvalue()
        if (root / anchor_path).exists():
            prior = (root / anchor_path).read_bytes()
            if not tensor_tree_equal(
                torch.load(io.BytesIO(prior), weights_only=True, map_location="cpu"), anchors
            ):
                raise ValueError("Existing_residual_anchors_immutable")
            anchor_raw = prior
        config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
        config_path = "experiments/configs/" + name + ".toml"
        files.update(
            {asset_path: raw, anchor_path: anchor_raw, config_path: render_toml(config).encode()}
        )
        entry = job(
            name,
            config_path,
            science.LIMIT,
            timeout=1800,
            dependencies=[r["run_name"] for r in original["source_runs"]],
        )
        entry.update(
            expected_unique_inputs=2,
            expected_condition_slots=12,
            evaluation_role=science.ROLE,
            feature_selection_allowed=False,
            layer_zero_based=own_layer,
            alpha=1.0,
            SAE_loaded=False,
            min_remaining_seconds=600,
        )
        entry["analysis"] = [
            {
                "argv": [
                    old.NATIVE_PYTHON,
                    SCRIPT_PATH,
                    "--analyze-run",
                    "{run_dir}",
                    "--queue",
                    old.AUDIT_QUEUE,
                    "--state",
                    old.AUDIT_STATE,
                ],
                "timeout_seconds": 900,
            }
        ]
        jobs.append(entry)
    return (
        files,
        jobs,
        {
            "status": "pure_proposals_only",
            "proposals": 3,
            "expected_unique_inputs_per_job": 2,
            "expected_total_slots": 36,
            "GPU_calls": 0,
            "queue_writes": 0,
            "SAE_loads": 0,
        },
    )


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    verify_source(asset, anchors, root=root, plan=plan, state=state)
    verify_source_zip(run, config, asset, root=root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Exact_completed_remote_residual_run_required")
    for filename, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[filename], expected):
            raise ValueError("Actual_frozen_residual_recipe_inventory_changed")
    saved = torch.load(run / "artifacts/source_anchors.pt", weights_only=True, map_location="cpu")
    if not tensor_tree_equal(saved, anchors):
        raise ValueError("Archived_source_anchors_changed")
    tensors = {
        n: torch.load(run / "artifacts" / (n + ".pt"), weights_only=True, map_location="cpu")
        for n in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in science.planned_attempts(asset["cases"])
    ]:
        raise ValueError("Exact_twelve_slot_alpha1_matrix_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    keys = {r["condition_key"] for r in rows}
    if (
        len(lookup) != len(rows)
        or len(keys) != len(rows)
        or set(lookup) != {(a["case_id"], a["arm"]) for a in attempts if a["status"] == "completed"}
        or any(
            set(tensors[n]) != keys for n in ("captured_states", "applied_states", "head_inputs")
        )
    ):
        raise ValueError("One_actual_call_and_tensor_per_completed_slot_required")
    for filename, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[filename], expected):
            raise ValueError("Exact_baseline_response_partitions_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    if set(tensors["frozen_posts"]) != set(cases) or set(values["control_receipts.json"]) != set(
        cases
    ):
        raise ValueError("Both_pair_physical_control_receipts_required")
    for cid, case in cases.items():
        h0 = tensors["captured_states"][cid + ":baseline"]
        captured = {"h0": h0, "head_input": tensors["head_inputs"][cid + ":baseline"]}
        science.base.verify_baseline(
            lookup[cid, "baseline"],
            captured,
            asset["source_OFF_rows"][cid],
            anchors["h0_by_case"][cid],
        )
        verify_measured_head(lookup[cid, "baseline"], captured, asset, anchors)
        donor = asset["donor_case_ids"][cid]
        posts, geometries = science.make_posts(
            h0,
            tensors["captured_states"][donor + ":baseline"],
            anchors["RD_directions"],
            donor_case_id=donor,
        )
        if not tensor_tree_equal(posts, tensors["frozen_posts"][cid]) or not typed_equal(
            geometries, values["control_receipts.json"][cid]
        ):
            raise ValueError("Canonical_exact_donor_BF16_and_RD_norm_posts_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            status = (
                "completed" if arm == "baseline" or geometries[arm]["available"] else "unavailable"
            )
            if attempt["status"] != status or (
                arm != "baseline"
                and not typed_equal(attempt.get("control_geometry"), geometries[arm])
            ):
                raise ValueError("Exact_unavailable_control_denominator_or_geometry_required")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        if key != cid + ":" + arm:
            raise ValueError("Exact_condition_tensor_key_required")
        audit_row(
            row,
            {**cases[cid], "evaluation_role": science.ROLE},
            config,
            {"head_input": tensors["head_inputs"][key], "residuals": {}},
            {cid + "::OFF": row["prompt_token_ids"]},
        )
        h0, actual = tensors["captured_states"][key], tensors["applied_states"][key]
        expected = (
            anchors["h0_by_case"][cid] if arm == "baseline" else tensors["frozen_posts"][cid][arm]
        )
        if not torch.equal(h0, anchors["h0_by_case"][cid]) or not torch.equal(actual, expected):
            raise ValueError("Actual_own_before_state_or_exact_BF16_post_changed")
        for field, value in (
            ("layer_zero_based", asset["layer_zero_based"]),
            (
                "module_path",
                science.base.native.native.BLOCK.format(layer=asset["layer_zero_based"]),
            ),
            ("token_position", "last_actual_native_prefill_token"),
            ("h0_sha256", tensor_digest(h0)),
            ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.base.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
            ("evaluation_role", science.ROLE),
            ("generation_calls", 1),
            ("generation_reused_noop", False),
            ("enable_thinking", False),
        ):
            if not typed_equal(row.get(field), value):
                raise ValueError("Actual_typed_last_token_physical_receipt_changed")
        if arm == "identity":
            science.verify_identity(
                row,
                {"head_input": tensors["head_inputs"][key]},
                lookup[cid, "baseline"],
                tensors["head_inputs"][cid + ":baseline"],
            )
        if arm != "baseline" and not typed_equal(
            row.get("control_geometry"), values["control_receipts.json"][cid][arm]
        ):
            raise ValueError("Actual_row_geometry_changed")
    runtime = values["runtime.json"]
    old.verify_source_model(values["model_proof.json"], asset)
    initial = asset["source_named_weight_snapshot"]
    if (
        not typed_equal(runtime.get("loaded_initial_weight_snapshot"), initial)
        or not typed_equal(runtime.get("final_weight_snapshot"), initial)
        or not typed_equal(runtime.get("restoration", {}).get("snapshot"), initial)
        or runtime.get("restoration", {}).get("passed") is not True
        or not typed_equal(runtime.get("model_proof"), values["model_proof.json"])
        or runtime.get("layer_zero_based") != asset["layer_zero_based"]
        or runtime.get("SAE_loaded") is not False
        or runtime.get("head_precision_cross_performed") is not False
        or runtime.get("failure") is not None
    ):
        raise ValueError("Actual_native_whole_weights_head_hooks_restoration_policy_required")
    summary = science.evaluate(
        rows,
        attempts,
        asset,
        completed=values["progress.json"].get("stage") == "complete",
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if (
        not typed_equal(summary, values["summary.json"])
        or summary["causal_protocol_gate"] is not True
    ):
        raise ValueError("FULL_residual_summary_recount_failed")
    if (
        not typed_equal(values["progress.json"].get("completed"), 12)
        or not typed_equal(values["progress.json"].get("total"), 12)
        or not typed_equal(receipt.get("baseline_rows"), 2)
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - 2)
    ):
        raise ValueError("Actual_FULL_generation_counts_changed")
    return {
        **summary,
        "status": "verified_FULL_native_whole_clean_last_token_patch",
        "run_name": asset["run_name"],
        "run_directory": run.relative_to(root).as_posix(),
        "job": science.JOB,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "FULL_all_member_hashes_verified": True,
        "counts": {
            "cases": 2,
            "baselines": 2,
            "interventions": len(rows) - 2,
            "planned_conditions": 12,
            "unavailable": summary["n_unavailable_conditions"],
        },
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
    proposal_path = (
        "experiments/plans/" + science.PREFIX + planner.digest(encoded(jobs))[:12] + ".json"
    )
    if args.prepare:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {
                **status,
                "prepared": args.prepare,
                "files": list(files),
                "proposal_path": proposal_path,
                "jobs": jobs,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

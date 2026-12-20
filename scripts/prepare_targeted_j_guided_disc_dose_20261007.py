"""Fresh bounded dose proposals and strict CPU FULL audits; no GPU or queue writes."""

from __future__ import annotations

import argparse
import copy
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_j_guided_disc_dose as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import j_guided_disc_dose as dose  # noqa: E402
from scripts import prepare_targeted_j_guided_bank_causal_20261007 as guided  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner, scanner, encoded = guided.planner, guided.scanner, guided.encoded
JOB_PATH = "experiments/jobs/targeted_j_guided_disc_dose.py"
SCRIPT_PATH = "scripts/prepare_targeted_j_guided_disc_dose_20261007.py"
CORE_PATH = "src/mindscopex_analysis/j_guided_disc_dose.py"
SOURCE_CLOSURE = (JOB_PATH, SCRIPT_PATH, CORE_PATH, *guided.SOURCE_CLOSURE)
DEFAULT_REFERENCE = (
    "results/runs/20261007-014713_research_20261007_targeted_j_guided_bank_causal_f86f912f3884"
)
REQUIRED = (
    *guided.REQUIRED,
    "reference_rows.json",
    "reference_verification.json",
    "dose_selection_receipt.json",
)


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = guided.source.config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config["run"]["job"] = science.JOB
    config["probe"].update(n_cases=2)
    config["causal"] = {
        "alpha_grid": list(dose.DOSES),
        "encoder_algorithm": scanner.ALGORITHM,
        "stage": "DISC_only_fixed_grid_strength_fit",
        "max_unique_inputs": 2,
        "maximum_condition_slots": 44,
        "old1p25_reference_generation_calls": 0,
        "CF_math_heldout_used_for_strength_fit": False,
    }
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def read_reference(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    proof = guided.audit_run(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    run = planner.repository_run(run_dir, Path(root).resolve())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, anchors = guided.load_inputs(config, root=root)
    rows = json.loads((run / "artifacts/response_ledger.json").read_bytes())
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs")
    }
    return proof, asset, anchors, rows, tensors


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    dose.validate_cases(asset["cases"])
    original, original_anchors = asset["reference_asset"], anchors["original_anchors"]
    guided.validate_asset_anchors(original, original_anchors, root=root)
    if (
        asset.get("evaluation_role") != dose.ROLE
        or not typed_equal(asset.get("alpha_grid"), list(dose.DOSES))
        or asset.get("selection_rule") != dose.RULE
        or type(asset.get("layer_zero_based")) is not int
        or asset["layer_zero_based"] != 55
        or asset.get("CF_math_heldout_used_for_strength_fit") is not False
        or type(asset.get("reference_generation_calls")) is not int
        or asset.get("reference_generation_calls") != 0
        or not typed_equal(asset["banks"], original["banks"])
        or not typed_equal(
            asset["source_named_weight_snapshot"], original["source_named_weight_snapshot"]
        )
        or set(anchors) != {"original_anchors", "reference_tensors"}
    ):
        raise ValueError("Frozen_DISC_only_dose_recipe_and_original_banks_required")
    for key in (
        "model_manifest",
        "sae_checkpoint_receipt",
        "source_OFF_rows",
        "source_fit_encodings",
        "source_h0_sha256",
        "encoder_algorithm",
        "encoder_protocol",
        "decoder_sha256",
        "J_source",
        "J_source_diagnostic",
        "J_source_baselines",
        "original_activation_banks",
        "selection_receipt",
        "selection_role",
        "heldout_reranking_allowed",
        "feature_selection_allowed",
    ):
        if not typed_equal(asset[key], original[key]):
            raise ValueError("Original_model_SAE_J_bank_and_encoder_recipe_changed")
    expected_cases = [c for c in original["cases"] if c["condition"] in {"trap", "clean"}]
    if not typed_equal(asset["cases"], expected_cases):
        raise ValueError("Exact_original_DISC_prompts_and_metadata_required")
    helpful = science.frozen.bank_arms(original["banks"])[science.frozen.HELPFUL]["feature_ids"]
    columns = [original_anchors["feature_ids"].tolist().index(fid) for fid in helpful]
    if asset["helpful15_decoder_sha256"] != tensor_digest(
        original_anchors["decoder_vectors"][:, columns].contiguous()
    ):
        raise ValueError("Exact_frozen_helpful15_decoder_SHA_required")
    keys = {c["case_id"] + ":" + a for c in asset["cases"] for a in dose.REFERENCE_ARMS}
    if {r["condition_key"] for r in asset["reference_rows"]} != keys:
        raise ValueError("Exactly_eight_archived1p25_reference_slots_required")
    if any(set(v) != keys for v in anchors["reference_tensors"].values()) or set(
        anchors["reference_tensors"]
    ) != {"captured_states", "applied_states", "head_inputs"}:
        raise ValueError("Every_archived_reference_h0_post_head_required")
    for row in asset["reference_rows"]:
        key = row["condition_key"]
        if (
            tensor_digest(anchors["reference_tensors"]["captured_states"][key]) != row["h0_sha256"]
            or tensor_digest(anchors["reference_tensors"]["applied_states"][key])
            != row["observed_post_sha256"]
        ):
            raise ValueError("Archived_reference_physical_state_receipt_changed")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    p, root = config["provenance"], Path(root)
    raw, anchor_raw = ((root / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if (
        planner.digest(raw) != p["cohort_sha256"]
        or planner.digest(anchor_raw) != p["anchor_sha256"]
    ):
        raise ValueError("Frozen_dose_asset_or_anchor_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], anchor_raw)
    ):
        raise ValueError("Exact_native_dose_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Complete_frozen_dose_source_closure_required")
    for path, sha in asset["source_code_sha256"].items():
        if scanner.file_sha(root / path) != sha:
            raise ValueError("Frozen_dose_source_closure_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def verify_reference_source(asset, anchors, *, root=ROOT, checkpoint=None, plan=None, state=None):
    proof, old, old_anchors, rows, tensors = read_reference(
        asset["reference_FULL"]["run_directory"],
        root=root,
        checkpoint=checkpoint,
        plan=plan,
        state=state,
    )
    keys = {r["condition_key"] for r in asset["reference_rows"]}
    if (
        not typed_equal(proof, asset["reference_FULL"])
        or not typed_equal(old, asset["reference_asset"])
        or not tensor_tree_equal(old_anchors, anchors["original_anchors"])
        or not typed_equal([r for r in rows if r["condition_key"] in keys], asset["reference_rows"])
        or any(
            not tensor_tree_equal(
                {k: v for k, v in values.items() if k in keys}, anchors["reference_tensors"][name]
            )
            for name, values in tensors.items()
        )
    ):
        raise ValueError("Actual_J_FULL_archived_reference_changed")
    return proof


def verify_baseline(row, captured, asset, anchors):
    old, original = asset["reference_asset"], anchors["original_anchors"]
    cid = row["case_id"]
    science.frozen.base.verify_baseline(
        row,
        captured,
        old["source_OFF_rows"][cid],
        original["h0_by_case"][cid],
        original["head_input_by_case"][cid],
    )
    guided.verify_J_baseline(row, captured, old, original)


def verify_reference_geometry(h0, encoding, asset, anchors, cid, directions):
    """Head exactness comes from archived FULL generation, not a hidden fresh forward."""
    old = asset["reference_asset"]
    posts, receipts = science.frozen.make_posts(
        h0,
        encoding,
        old["banks"],
        directions,
        anchors["original_anchors"]["RD_directions"],
    )
    rows = {r["condition_key"]: r for r in asset["reference_rows"]}
    result = {}
    for arm in dose.REFERENCE_ARMS:
        key = cid + ":" + arm
        row = rows[key]
        ref = anchors["reference_tensors"]
        if (
            not receipts[arm]["available"]
            or not torch.equal(ref["captured_states"][key], h0)
            or not torch.equal(ref["applied_states"][key], posts[arm])
            or not typed_equal(row["control_geometry"], receipts[arm])
        ):
            raise ValueError("Archived1p25_current_own_encoding_physical_reference_changed")
        result[arm] = {
            "reference_condition_key": key,
            "generation_calls_in_this_experiment": 0,
            "source_archive_sha256": asset["reference_FULL"]["archive_sha256"],
            "h0_sha256": tensor_digest(h0),
            "post_sha256": tensor_digest(posts[arm]),
            "head_input_sha256": tensor_digest(ref["head_inputs"][key]),
            "raw_head_metrics_sha256": planner.digest(encoded(row["first_head_logits"])),
            "same_native_prompt_model_named_weights": True,
            "archived_FULL_head_verified_no_fresh_forward": True,
        }
    return result


def build_inputs(
    *, root=ROOT, reference_run=DEFAULT_REFERENCE, checkpoint=None, plan=None, state=None
):
    root = Path(root).resolve()
    proof, old, original, rows, tensors = read_reference(
        reference_run,
        root=root,
        checkpoint=checkpoint,
        plan=plan,
        state=state,
    )
    cases = [c for c in old["cases"] if c["condition"] in {"trap", "clean"}]
    dose.validate_cases(cases)
    keys = {c["case_id"] + ":" + a for c in cases for a in dose.REFERENCE_ARMS}
    code = {p: scanner.file_sha(root / p) for p in SOURCE_CLOSURE}
    name = (
        science.PREFIX + planner.digest(encoded([proof["archive_sha256"], code, dose.DOSES]))[:12]
    )
    asset = {
        **copy.deepcopy(old),
        "run_name": name,
        "evaluation_role": dose.ROLE,
        "cases": cases,
        "reference_asset": old,
        "reference_FULL": proof,
        "reference_rows": [r for r in rows if r["condition_key"] in keys],
        "reference_generation_calls": 0,
        "alpha_grid": list(dose.DOSES),
        "selection_rule": dose.RULE,
        "CF_math_heldout_used_for_strength_fit": False,
        "source_code_sha256": code,
        "interpretation_limit": dose.LIMIT,
    }
    helpful = science.frozen.bank_arms(old["banks"])[science.frozen.HELPFUL]["feature_ids"]
    columns = [original["feature_ids"].tolist().index(fid) for fid in helpful]
    asset["helpful15_decoder_sha256"] = tensor_digest(
        original["decoder_vectors"][:, columns].contiguous()
    )
    anchors = {
        "original_anchors": original,
        "reference_tensors": {
            name: {k: v for k, v in values.items() if k in keys} for name, values in tensors.items()
        },
    }
    validate_asset_anchors(asset, anchors, root=root)
    asset_path, anchor_path = ("experiments/assets/" + name + s for s in (".json", ".pt"))
    raw = encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    if (root / anchor_path).exists():
        prior = (root / anchor_path).read_bytes()
        if not tensor_tree_equal(
            torch.load(io.BytesIO(prior), map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("Existing_dose_anchors_immutable")
        anchor_raw = prior
    config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config_path = "experiments/configs/" + name + ".toml"
    files = {asset_path: raw, anchor_path: anchor_raw, config_path: render_toml(config).encode()}
    entry = job(name, config_path, dose.LIMIT, timeout=3600, dependencies=[proof["run_name"]])
    entry.update(
        expected_unique_inputs=2,
        expected_condition_slots=44,
        maximum_generation_calls=44,
        evaluation_role=dose.ROLE,
        fixed_alpha_grid=list(dose.DOSES),
        reference_generation_calls=0,
        feature_selection_allowed=False,
        layer_zero_based=55,
    )
    entry["analysis"] = [
        {
            "argv": [
                guided.source.NATIVE_PYTHON,
                SCRIPT_PATH,
                "--analyze-run",
                "{run_dir}",
                "--queue",
                guided.source.AUDIT_QUEUE,
                "--state",
                guided.source.AUDIT_STATE,
            ],
            "timeout_seconds": 900,
        }
    ]
    return (
        files,
        [entry],
        {
            "status": "DISC_fixed_dose_proposal_only",
            "proposals": 1,
            "maximum_generation_calls": 44,
            "GPU_calls": 0,
            "queue_writes": 0,
        },
    )


def sealed_receipt(summary, asset, *, run_directory, archive_sha256, config_sha256):
    if summary.get("causal_protocol_gate") is not True:
        raise ValueError("Strict_FULL_dose_gate_required_for_transfer_receipt")
    return {
        "source_run_directory": run_directory,
        "source_archive_sha256": archive_sha256,
        "source_code_sha256": asset["source_code_sha256"],
        "config_sha256": config_sha256,
        "bank_helpful15": science.frozen.bank_arms(asset["banks"])[science.frozen.HELPFUL],
        "decoder_sha256": asset["decoder_sha256"],
        "decoder_sha256_scope": "original24_union_not_helpful15_only",
        "helpful15_decoder_sha256": asset["helpful15_decoder_sha256"],
        "DISC_case_ids": [c["case_id"] for c in asset["cases"]],
        "pair_id": science.frozen.PAIR_ID,
        "layer_zero_based": 55,
        "selection": summary["selection"],
        "source_named_weight_snapshot": asset["source_named_weight_snapshot"],
        "sae_checkpoint_receipt": asset["sae_checkpoint_receipt"],
        "encoder_protocol": asset["encoder_protocol"],
        "positive_own_coefficients_only": True,
        "before_any_CF_math_heldout_transfer": True,
        "reference_J_FULL_archive_sha256": asset["reference_FULL"]["archive_sha256"],
        "independent_final_validation": False,
    }


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, required=REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    verify_reference_source(
        asset, anchors, root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_native_dose_remote_job_identity_required")
    for name, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
        ("reference_rows.json", asset["reference_rows"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Actual_dose_recipe_or_reference_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as zipped:
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if (
                zipped.namelist().count(path) != 1
                or zipped.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Exact_uploaded_dose_source_and_inputs_required")
    saved = torch.load(run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True)
    if not tensor_tree_equal(saved, anchors):
        raise ValueError("Actual_dose_source_anchors_changed")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in dose.planned_attempts(asset["cases"])
    ]:
        raise ValueError("Exact_two_DISC_fixed_grid44_slot_matrix_required")
    if len({r["condition_key"] for r in rows}) != len(rows) or {
        (r["case_id"], r["arm"]) for r in rows
    } != {(a["case_id"], a["arm"]) for a in attempts if a["status"] in {"completed", "aliased"}}:
        raise ValueError("One_response_per_available_dose_slot_required")
    for name, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Actual_dose_ledger_partition_changed")
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    keys = {r["condition_key"] for r in rows}
    if any(set(tensors[n]) != keys for n in ("captured_states", "applied_states", "head_inputs")):
        raise ValueError("All_actual_dose_state_head_tensors_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        pin = asset["sae_checkpoint_receipt"]
        checkpoint = hf_hub_download(
            pin["repo_id"], pin["filename"], revision=pin["revision"], local_files_only=True
        )
    sae, pin = scanner.load_local_pinned_sae(checkpoint)
    if not typed_equal(pin, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_pinned_own_SAE_receipt_changed")
    original = anchors["original_anchors"]
    directions = {
        fid: original["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(original["feature_ids"].tolist())
    }
    if any(not torch.equal(d, sae.W_dec[:, fid]) for fid, d in directions.items()):
        raise ValueError("Actual_own_L55_decoder_changed")
    lookup = {r["condition_key"]: r for r in rows}
    cases = {c["case_id"]: c for c in asset["cases"]}
    if any(
        set(v) != set(cases)
        for v in (
            values["sparse_activations.json"],
            values["control_receipts.json"],
            tensors["frozen_posts"],
            values["reference_verification.json"],
        )
    ):
        raise ValueError("Every_own_DISC_encoding_geometry_and_reference_required")
    for cid, case in cases.items():
        baseline_key = cid + ":baseline"
        h0 = tensors["captured_states"][baseline_key]
        verify_baseline(
            lookup[baseline_key],
            {"h0": h0, "head_input": tensors["head_inputs"][baseline_key]},
            asset,
            anchors,
        )
        encoding = scanner.canonical_encode(h0, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_own_DISC_canonical_encoding_changed")
        posts, geometries = dose.make_posts(
            h0, encoding, asset["banks"], directions, original["RD_directions"]
        )
        if not tensor_tree_equal(posts, tensors["frozen_posts"][cid]) or not typed_equal(
            geometries, values["control_receipts.json"][cid]
        ):
            raise ValueError("Fixed_dose_BF16_posts_or_norm_receipts_changed")
        reference = verify_reference_geometry(h0, encoding, asset, anchors, cid, directions)
        if not typed_equal(reference, values["reference_verification.json"][cid]):
            raise ValueError("Zero_replay_reference_proof_changed")
        prior = []
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm, key = attempt["arm"], cid + ":" + attempt["arm"]
            target = h0 if arm == "baseline" else posts[arm]
            available = arm == "baseline" or geometries[arm]["available"]
            duplicate = (
                None
                if arm in {"baseline", "identity"}
                else next(
                    (
                        r
                        for r in prior
                        if torch.equal(tensors["applied_states"][r["condition_key"]], target)
                    ),
                    None,
                )
            )
            expected = "unavailable" if not available else "aliased" if duplicate else "completed"
            if attempt["status"] != expected or (
                arm != "baseline" and not typed_equal(attempt["control_geometry"], geometries[arm])
            ):
                raise ValueError("Actual_dose_alias_unavailable_denominator_changed")
            if not available:
                continue
            row = lookup[key]
            if duplicate:
                wanted = dose.alias_row(duplicate, arm, geometries[arm])
                actual_key = wanted["alias_of_condition_key"]
                if (
                    not typed_equal(row, wanted)
                    or attempt.get("alias_of_condition_key") != actual_key
                    or any(
                        not torch.equal(tensors[n][key], tensors[n][actual_key])
                        for n in ("captured_states", "applied_states", "head_inputs")
                    )
                ):
                    raise ValueError("Alias_must_equal_prior_actual_generation_exactly")
            else:
                audit_row(
                    row,
                    {**case, "evaluation_role": dose.ROLE},
                    config,
                    {"head_input": tensors["head_inputs"][key], "residuals": {}},
                    {cid + "::OFF": row["prompt_token_ids"]},
                )
            if not torch.equal(tensors["captured_states"][key], h0) or not torch.equal(
                tensors["applied_states"][key], target
            ):
                raise ValueError("Actual_dose_native_h0_or_applied_post_changed")
            for field, expected_value in (
                ("layer_zero_based", 55),
                ("module_path", science.frozen.base.native.native.BLOCK.format(layer=55)),
                ("token_position", "last_actual_native_prefill_token"),
                ("h0_sha256", tensor_digest(h0)),
                ("observed_post_sha256", tensor_digest(target)),
                ("actual_delta_sha256", tensor_digest(target.float() - h0.float())),
                ("actual_edit_l2", science.frozen.base.physical_norm(target.float() - h0.float())),
                ("prefill_capture_count", 1),
                ("applied_prefill_capture_count", 1),
                ("evaluation_role", dose.ROLE),
                ("generation_calls", 0 if duplicate else 1),
                ("generation_reused_noop", bool(duplicate)),
                ("seed", 42),
                ("enable_thinking", False),
            ):
                if not typed_equal(row.get(field), expected_value):
                    raise ValueError("Actual_dose_typed_native_physical_receipt_changed")
            if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[arm]):
                raise ValueError("Actual_dose_row_geometry_changed")
            if arm == "identity" and (
                any(
                    not typed_equal(row[f], lookup[baseline_key][f])
                    for f in (
                        "raw_text",
                        "generated_token_ids",
                        "prompt_token_ids",
                        "first_head_logits",
                    )
                )
                or not torch.equal(
                    tensors["head_inputs"][key], tensors["head_inputs"][baseline_key]
                )
            ):
                raise ValueError("Actual_native_identity_head_or_output_changed")
            prior.append(row)
    runtime = values["runtime.json"]
    guided.source.verify_source_model(values["model_proof.json"], asset["reference_asset"])
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if (
        not typed_equal(initial, final)
        or not typed_equal(initial, asset["source_named_weight_snapshot"])
        or initial.get("head_dtype") != "torch.bfloat16"
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(runtime["restoration"].get("snapshot"), initial)
        or runtime.get("failure") is not None
        or not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("head_precision_cross_performed") is not False
        or runtime.get("evaluation_role") != dose.ROLE
        or type(runtime.get("layer_zero_based")) is not int
        or runtime["layer_zero_based"] != 55
        or runtime.get("encoder_algorithm") != asset["encoder_algorithm"]
        or not typed_equal(runtime.get("encoder_protocol"), asset["encoder_protocol"])
        or not typed_equal(
            runtime.get("reference_verification"), values["reference_verification.json"]
        )
    ):
        raise ValueError("Actual_native_whole_weights_encoder_reference_restoration_required")
    progress = values["progress.json"]
    result = dose.evaluate(
        rows,
        attempts,
        asset,
        completed=progress.get("stage") == "complete",
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if (
        not typed_equal(result, values["summary.json"])
        or result["causal_protocol_gate"] is not True
        or not typed_equal(progress.get("completed"), 44)
        or not typed_equal(progress.get("total"), 44)
        or not typed_equal(receipt.get("baseline_rows"), 2)
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - 2)
    ):
        raise ValueError("FULL_native_dose_and_denominator_recount_failed")
    expected_selection = {
        **result["selection"],
        "before_any_CF_math_heldout_transfer": True,
        "source_J_FULL_archive_sha256": asset["reference_FULL"]["archive_sha256"],
        "response_ledger_sha256": hashes["response_ledger.json"],
        "attempt_ledger_sha256": hashes["attempt_ledger.json"],
    }
    if not typed_equal(values["dose_selection_receipt.json"], expected_selection):
        raise ValueError("Immutable_DISC_only_strength_selection_receipt_changed")
    directory = run.relative_to(root).as_posix()
    sealed = sealed_receipt(
        result,
        asset,
        run_directory=directory,
        archive_sha256=receipt["archive_sha256"],
        config_sha256=scanner.file_sha(run / "config.toml"),
    )
    return {
        **result,
        "status": "verified_FULL_native_BF16_DISC_fixed_dose_development",
        "run_name": config["run"]["name"],
        "run_directory": directory,
        "job": science.JOB,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "sealed_receipt": sealed,
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", default=DEFAULT_REFERENCE)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    parser.add_argument("--analyze-run", type=Path)
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.analyze_run or args.audit_run:
        run = args.analyze_run or args.audit_run
        proof = audit_run(run, checkpoint=args.checkpoint, plan=plan, state=state)
        if args.analyze_run:
            save_fixed(run / "sealed_dose_receipt.json", encoded(proof["sealed_receipt"]))
            atomic_json(run / "analysis.json", proof)
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, status = build_inputs(
        reference_run=args.reference_run, checkpoint=args.checkpoint, plan=plan, state=state
    )
    if args.prepare:
        for path, payload in files.items():
            save_fixed(ROOT / path, payload)
        if args.proposal_path:
            save_fixed(args.proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {**status, "files": list(files), "jobs": jobs, "prepared": args.prepare},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

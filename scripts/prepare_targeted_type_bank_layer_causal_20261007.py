"""Pure own-layer proposals and strict FULL audits; never a queue/Colab writer.

Default comparison is L47/L63 on transport02 trap/clean and two fixed CF inputs.
L55 requires explicit old-preset references and identical protocols are skipped.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_layer_causal as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as core  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as base_builder  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner = base_builder.planner
encoded = planner.encoded
JOB_PATH = "experiments/jobs/targeted_type_bank_layer_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_type_bank_layer_causal_20261007.py"
WRAPPER_PATH = "scripts/scan_targeted_type_features_multilayer_20261007.py"
BASE_JOB_SHA = "9dec9dd849c8061d0dfdfeccbed946c7ec45593e2001bce2676137c93aecda12"
BASE_HELPER_SHA = "d8bbdc572349cfca6b6fc89301632c7d2b9c439ee898f8b37e00caa2c4a71e69"
SOURCE_CLOSURE = tuple(dict.fromkeys((
    JOB_PATH, SCRIPT_PATH, WRAPPER_PATH,
    "scripts/verify_targeted_27b_sae_layer_manifest_20261007.py", own.MANIFEST_PATH,
    "scripts/prepare_targeted_type_bank_causal_20261007.py",
    *base_builder.SOURCE_CLOSURE,
)))
REQUIRED = base_builder.REQUIRED
ANCHOR_KEYS = {
    "h0_by_case", "head_input_by_case", "feature_ids", "decoder_vectors", "decoder_bias",
    "RD_directions", "layer_zero_based",
}


def verify_frozen_support(root=ROOT):
    for path, digest in ((base_builder.JOB_PATH, BASE_JOB_SHA),
                         (base_builder.SCRIPT_PATH, BASE_HELPER_SHA)):
        if core.file_sha(Path(root) / path) != digest:
            raise ValueError("Existing_frozen_L55_support_source_changed")


def source_cases(bundle, *, root=ROOT, plan=None, state=None):
    """Re-audit actual FULL source and select this layer's existing cache only."""
    layer = science.checked_layer(bundle["layer_zero_based"])
    cases, rows, h0s, heads = {}, {}, {}, {}
    for expected in bundle["source_runs"]:
        record, contents = planner.collect_source(
            expected["run_directory"], root=root, plan=plan, state=state,
        )
        if contents is None or not typed_equal(record, expected):
            raise ValueError("Own_layer_original_FULL_source_provenance_changed")
        run = planner.repository_run(expected["run_directory"], root)
        path = run / "artifacts" / expected["cache"]["file"]
        if core.file_sha(path) != expected["cache"]["file_sha256"]:
            raise ValueError("Own_layer_FULL_source_cache_file_changed")
        cache = torch.load(path, map_location="cpu", weights_only=True)
        generic = expected["job"] == planner.TARGETED_JOB
        off = {r["case_id"]: r for r in contents["rows"] if r["enable_thinking"] is False}
        for case in contents["cases"]:
            cid = case["case_id"]
            if cid in cases:
                raise ValueError("Duplicate_FULL_recipient_case_not_allowed")
            vector = cache[cid + "::OFF"]["residuals"][layer] if generic else cache[cid][layer]
            science.base.checked_vector(vector, torch.bfloat16)
            expected_hash = expected["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"][
                str(layer)]
            if tensor_digest(vector) != expected_hash:
                raise ValueError("Exact_own_layer_FULL_cached_h0_SHA_required")
            cases[cid], rows[cid], h0s[cid] = case, off[cid], vector.clone().contiguous()
            if generic:
                heads[cid] = cache[cid + "::OFF"]["head_input"].clone().contiguous()
    return cases, rows, h0s, heads


def verify_candidate_bundle(bundle, tensors, sae, sae_receipt, *, root=ROOT, plan=None, state=None):
    """No causal outcomes are read: replay only frozen DISC source bank construction."""
    layer = science.checked_layer(bundle["layer_zero_based"])
    if (not typed_equal(bundle["encoder_protocol"], own.encoder_protocol(layer, root=root))
            or bundle["encoder_algorithm"] != bundle["encoder_protocol"]["algorithm"]
            or not typed_equal(bundle["sae_checkpoint_receipt"], sae_receipt)
            or sae.layer != layer):
        raise ValueError("Exact_own_layer_encoder_and_SAE_namespace_required")
    cases, rows, h0s, heads = source_cases(bundle, root=root, plan=plan, state=state)
    saved = tensors[bundle["tensor_bundle_key"]]
    fit_ids = set(bundle["fit_case_ids"])
    if (type(saved.get("layer_zero_based")) is not int or saved["layer_zero_based"] != layer
            or set(saved["h0_by_case"]) != fit_ids or not fit_ids <= cases.keys()):
        raise ValueError("Exact_own_layer_DISC_fit_tensor_inventory_required")
    for cid in fit_ids:
        if not torch.equal(saved["h0_by_case"][cid], h0s[cid]):
            raise ValueError("Frozen_own_layer_DISC_h0_changed")
    recalculated = {cid: own.canonical_layer_encode(h0s[cid], sae) for cid in sorted(fit_ids)}
    if not typed_equal(recalculated, bundle["signed_topk50_encodings"]):
        raise ValueError("Frozen_own_layer_DISC_signed_encoding_changed")
    actual = planner.plan_runs(
        [r["run_directory"] for r in bundle["source_runs"]], root=root, plan=plan, state=state,
    )
    cohorts = [c for c in actual["cohorts"] if c["dataset_sha256"] == bundle["dataset_sha256"]
               and c["model_regime"]["key"] == bundle["model_regime"]["key"]]
    if len(cohorts) != 1:
        raise ValueError("Unique_own_layer_FULL_source_model_regime_required")
    compiled = own.compile_layer_banks(cohorts[0]["paired_gates"], recalculated, layer)
    for bank in compiled["banks"]:
        bank["decoder_columns_sha256"] = core.tensor_sha(
            sae.W_dec[:, bank["feature_ids"]].contiguous())
    if not typed_equal(compiled, bundle["selection"]):
        raise ValueError("Frozen_DISC_only_own_layer_bank_selection_changed")
    union = sorted({fid for bank in compiled["banks"] for fid in bank["feature_ids"]})
    if (saved["feature_ids"].dtype != torch.long or saved["feature_ids"].tolist() != union
            or not torch.equal(saved["decoder_vectors"], sae.W_dec[:, union].contiguous())
            or not torch.equal(saved["decoder_bias"], sae.b_dec)
            or tensor_digest(saved["decoder_vectors"]) != bundle["decoder_tensor_sha256"]):
        raise ValueError("Exact_own_layer_selected_decoder_columns_required")
    return cases, rows, h0s, heads, recalculated


def comparison_signature(asset, anchors):
    """Physical/source equality, not differing report/bundle IDs, avoids L55 repeats."""
    arm_banks = science.base.bank_arms(asset["banks"])
    directions = {fid: anchors["decoder_vectors"][:, i].contiguous()
                  for i, fid in enumerate(anchors["feature_ids"].tolist())}
    posts = {}
    for cid in sorted(anchors["h0_by_case"]):
        encoding = asset["source_fit_encodings"].get(cid)
        if encoding is not None:
            own_posts, _ = science.base.make_posts(
                anchors["h0_by_case"][cid], encoding, asset["banks"], directions,
                anchors["RD_directions"],
            )
            posts[cid] = own_posts
    return {
        "case_ids": [c["case_id"] for c in asset["cases"]],
        "cases": asset["cases"], "alpha": asset["alpha"],
        "bank_ids_by_arm": {arm: bank["feature_ids"] for arm, bank in arm_banks.items()},
        "width_aliases": {arm: bank["requested_widths"] for arm, bank in arm_banks.items()},
        "original_DISC_pair_ids": asset["original_DISC_pair_ids"],
        "model_regime": asset["source_model_regime"],
        "named_weights": asset["source_named_weight_snapshot"],
        "source_OFF_rows": asset["source_OFF_rows"],
        "own_sparse": {cid: science.base.sparse_mapping(enc)
                       for cid, enc in asset["source_fit_encodings"].items()},
        "h0s": anchors["h0_by_case"], "heads": anchors["head_input_by_case"],
        "decoder_ids": anchors["feature_ids"], "decoder_vectors": anchors["decoder_vectors"],
        "physical_posts_of_fit_recipients": posts,
        "RD_directions": anchors["RD_directions"],
    }


def skip_identical_l55(asset, anchors, references, *, root=ROOT):
    if asset["layer_zero_based"] != 55:
        return False
    if not references:
        raise ValueError("Explicit_existing_L55_preset_reference_required")
    current = comparison_signature(asset, anchors)
    for reference in references:
        path = Path(reference)
        config = tomllib.loads((path if path.is_absolute() else Path(root) / path).read_text())
        previous, previous_anchors = base_builder.load_inputs(config, root=root)
        if tensor_tree_equal(current, comparison_signature(previous, previous_anchors)):
            return True
    return False


def verify_scanner_link(asset, anchors, *, root=ROOT):
    """Independently bind the submitted bank to its frozen DISC-only scanner output."""
    expected = asset["scanner_provenance"]
    report, tensors, receipt = base_builder.read_scanner_bundle(
        expected["scanner_directory"], root=root)
    if report is None or tensors is None or not typed_equal(receipt, expected):
        raise ValueError("Original_immutable_multilayer_scanner_receipt_required")
    matches = [b for b in report["bundles"] if b["bundle_id"] == asset["bundle_id"]]
    if len(matches) != 1:
        raise ValueError("Unique_original_own_layer_scanner_bundle_required")
    bundle = matches[0]
    for key, value in (("layer_zero_based", asset["layer_zero_based"]),
                       ("encoder_protocol", asset["encoder_protocol"]),
                       ("model_regime", asset["source_model_regime"]),
                       ("native_named_weight_snapshot", asset["source_named_weight_snapshot"]),
                       ("source_runs", asset["source_runs"])):
        if not typed_equal(bundle[key], value):
            raise ValueError("Original_scanner_layer_or_source_regime_changed")
    groups = base_builder.candidate_groups(bundle)
    banks = groups.get((asset["primary_type"], asset["behavior_gate"], asset["bank_scope"]))
    if banks is None or not typed_equal(banks, asset["banks"]):
        raise ValueError("Original_fixed_DISC_bank_IDs_or_support_changed")
    required_fit = {c["case_id"] for c in asset["cases"] if c["condition"] in {"trap", "clean"}}
    expected_enc = {cid: bundle["signed_topk50_encodings"][cid] for cid in sorted(required_fit)}
    if not typed_equal(expected_enc, asset["source_fit_encodings"]):
        raise ValueError("Original_DISC_encoding_not_heldout_or_CF_required")
    prior = tensors[bundle["tensor_bundle_key"]]
    if not typed_equal(prior["layer_zero_based"], asset["layer_zero_based"]):
        raise ValueError("Original_own_layer_scanner_tensor_namespace_changed")
    for cid in required_fit:
        if not torch.equal(prior["h0_by_case"][cid], anchors["h0_by_case"][cid]):
            raise ValueError("Original_own_layer_scanner_fit_h0_changed")
    positions = {fid: i for i, fid in enumerate(prior["feature_ids"].tolist())}
    indices = [positions[fid] for fid in anchors["feature_ids"].tolist()]
    if not torch.equal(prior["decoder_vectors"][:, indices].contiguous(),
                       anchors["decoder_vectors"]):
        raise ValueError("Original_own_layer_scanner_decoder_columns_changed")
    return True


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = base_builder.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    config["probe"]["layer_zero_based"] = asset["layer_zero_based"]
    config["causal"]["encoder_algorithm"] = asset["encoder_algorithm"]
    config["causal"]["paired_CF_inputs"] = 4
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    config["provenance"]["multilayer_scanner_source_path"] = WRAPPER_PATH
    config["provenance"]["multilayer_scanner_source_sha256"] = asset["source_code_sha256"][
        WRAPPER_PATH]
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    layer = science.checked_layer(asset.get("layer_zero_based"))
    if (asset.get("evaluation_role") != science.ROLE or asset.get("alpha") != science.ALPHA
            or type(asset.get("alpha")) is not float or asset.get("stage") != "discovery_causal"
            or asset.get("feature_selection_allowed") is not False
            or asset.get("heldout_reranking_allowed") is not False
            or not typed_equal(asset["encoder_protocol"], own.encoder_protocol(layer, root=root))
            or asset["encoder_algorithm"] != asset["encoder_protocol"]["algorithm"]):
        raise ValueError("Frozen_own_layer_causal_recipe_required")
    cases = asset["cases"]
    if (len(cases) != 4 or len({c["case_id"] for c in cases}) != 4
            or {c["pair_id"] for c in cases} != {science.PAIR_ID}
            or {c["condition"] for c in cases}
            != {"trap", "clean", "counterfactual_1", "counterfactual_2"}
            or any(c["split"] != ("discovery" if c["condition"] in {"trap", "clean"}
                                  else "safety_only") for c in cases)):
        raise ValueError("Exact_transport02_DISC_pair_and_two_safety_CF_required")
    banks = science.base.bank_arms(asset["banks"])
    for bank in banks.values():
        if (type(bank.get("layer_zero_based")) is not int or bank["layer_zero_based"] != layer
                or not bank["bank_id"].startswith(f"L{layer}_")
                or bank.get("feature_IDs_copied_from_other_layer") is not False
                or science.PAIR_ID not in bank["eligible_pair_ids"]
                or any(type(fid) is not int or not 0 <= fid < 81920
                       for fid in bank["feature_ids"])):
            raise ValueError("Own_layer_supported_feature_ID_namespace_required")
    if (set(anchors) != ANCHOR_KEYS or type(anchors["layer_zero_based"]) is not int
            or anchors["layer_zero_based"] != layer):
        raise ValueError("Exact_own_layer_anchor_inventory_required")
    ids = sorted({fid for b in asset["banks"] for fid in b["feature_ids"]})
    if (anchors["feature_ids"].dtype != torch.long or anchors["feature_ids"].tolist() != ids
            or anchors["decoder_vectors"].dtype != torch.float32
            or anchors["decoder_vectors"].shape != (5120, len(ids))
            or not bool(torch.isfinite(anchors["decoder_vectors"]).all())
            or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]):
        raise ValueError("Exact_own_layer_decoder_coordinates_and_SHA_required")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    case_ids = {c["case_id"] for c in cases}
    if (set(anchors["h0_by_case"]) != case_ids or set(asset["source_OFF_rows"]) != case_ids
            or set(asset["source_h0_sha256"]) != case_ids
            or set(anchors["head_input_by_case"]) - case_ids
            or set(anchors["RD_directions"]) != set(science.SEEDS)):
        raise ValueError("Every_recipient_own_source_and_three_RD_seeds_required")
    for cid, h0 in anchors["h0_by_case"].items():
        science.base.checked_vector(h0, torch.bfloat16)
        if tensor_digest(h0) != asset["source_h0_sha256"][cid]:
            raise ValueError("Exact_own_layer_recipient_h0_SHA_required")
    for head in anchors["head_input_by_case"].values():
        science.base.checked_vector(head, torch.bfloat16)
    expected_random = science.base.frozen_random_directions()
    if not tensor_tree_equal(anchors["RD_directions"], expected_random):
        raise ValueError("Prespecified_exact_RD_direction_bytes_required")
    pin = asset["sae_checkpoint_receipt"]
    manifest = own.load_manifest(root)
    entry = next(row for row in manifest["layers"] if row["layer"] == layer)
    for key, expected in (("repo_id", manifest["repo_id"]), ("revision", manifest["revision"]),
                          ("filename", entry["filename"]), ("file_sha256", entry["lfs_sha256"]),
                          ("layer_zero_based", layer)):
        if not typed_equal(pin.get(key), expected):
            raise ValueError("Actual_own_layer_official_SAE_pin_required")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    verify_frozen_support(root)
    provenance = config["provenance"]
    raw = (Path(root) / provenance["cohort_path"]).read_bytes()
    anchor_raw = (Path(root) / provenance["anchor_path"]).read_bytes()
    if (planner.digest(raw) != provenance["cohort_sha256"]
            or planner.digest(anchor_raw) != provenance["anchor_sha256"]):
        raise ValueError("Frozen_own_layer_asset_or_anchor_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(
            asset, provenance["cohort_path"], raw, provenance["anchor_path"], anchor_raw)):
        raise ValueError("Exact_own_layer_native_causal_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Complete_frozen_source_closure_required")
    for path, expected in asset["source_code_sha256"].items():
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Own_layer_causal_source_closure_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def build_inputs(bundle_dir, *, checkpoint_paths=None, layers=(47, 63), reference55_configs=(),
                 root=ROOT, plan=None, state=None):
    """Pure proposals. Missing FULL/local SAE yields waiting, not partial success."""
    root = Path(root).resolve()
    requested = own.checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if set(paths) - set(requested):
        raise ValueError("Unknown_or_unrequested_layer_checkpoint")
    verify_frozen_support(root)
    report, tensors, scanner_receipt = base_builder.read_scanner_bundle(bundle_dir, root=root)
    status = {"status": "waiting_multilayer_scanner", "proposals": 0, "layers": [],
              "queue_writes": 0, "GPU_calls": 0, "scanner_provenance": scanner_receipt}
    if report is None or tensors is None:
        return {}, [], status
    manifest = own.load_manifest(root)
    model_manifest = json.loads((root / base_builder.MODEL_MANIFEST_PATH).read_bytes())["models"][
        core.MODEL]
    code_sha = {path: core.file_sha(root / path) for path in SOURCE_CLOSURE}
    files, jobs = {}, []
    for layer in requested:
        bundles = [bundle for bundle in report["bundles"]
                   if bundle.get("layer_zero_based") == layer]
        if not bundles:
            status["layers"].append({"layer_zero_based": layer, "status": "waiting_own_layer_bank"})
            continue
        if layer not in paths or not Path(paths[layer]).is_file():
            status["layers"].append({"layer_zero_based": layer,
                                     "status": "waiting_existing_local_own_layer_SAE"})
            continue
        sae, sae_receipt = own.load_local_layer_sae(paths[layer], layer, manifest)
        layer_count = 0
        for bundle in bundles:
            if not bundle["selection"]["banks"]:
                continue
            cases, rows, h0s, heads, encodings = verify_candidate_bundle(
                bundle, tensors, sae, sae_receipt, root=root, plan=plan, state=state,
            )
            unit = base_builder.pair_units(cases, [science.PAIR_ID], split="discovery")[0]
            for (kind, gate, scope), banks in sorted(base_builder.candidate_groups(bundle).items()):
                eligible = sorted({pid for bank in banks for pid in bank["eligible_pair_ids"]})
                if science.PAIR_ID not in eligible:
                    continue
                name_key = planner.digest(encoded([bundle["bundle_id"], scanner_receipt[
                    "manifest_sha256"], kind, gate, science.PAIR_ID]))[:12]
                name = science.PREFIX + f"L{layer}_" + name_key
                ids = sorted({fid for bank in banks for fid in bank["feature_ids"]})
                case_ids = [case["case_id"] for case in unit]
                asset = {
                    "schema_version": 1, "run_name": name, "evaluation_role": science.ROLE,
                    "stage": "discovery_causal", "layer_zero_based": layer,
                    "bundle_id": bundle["bundle_id"], "banks": banks, "bank_scope": scope,
                    "primary_type": kind, "behavior_gate": gate, "alpha": science.ALPHA,
                    "encoder_algorithm": bundle["encoder_algorithm"],
                    "encoder_protocol": bundle["encoder_protocol"], "cases": unit,
                    "source_OFF_rows": {cid: rows[cid] for cid in case_ids},
                    "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in case_ids},
                    "source_fit_encodings": {cid: encodings[cid] for cid in case_ids
                                             if cid in encodings},
                    "source_model_regime": bundle["model_regime"],
                    "source_named_weight_snapshot": bundle["native_named_weight_snapshot"],
                    "model_manifest": model_manifest, "sae_checkpoint_receipt": sae_receipt,
                    "decoder_sha256": tensor_digest(sae.W_dec[:, ids].contiguous()),
                    "source_code_sha256": code_sha, "scanner_provenance": scanner_receipt,
                    "source_runs": bundle["source_runs"], "original_DISC_pair_ids": eligible,
                    "feature_selection_allowed": False, "heldout_reranking_allowed": False,
                    "target_pair_selected_after_behavior": True,
                    "layer_influence_maximum_claim": False,
                    "interpretation_limit": science.LIMIT,
                }
                anchors = {
                    "layer_zero_based": layer, "h0_by_case": {cid: h0s[cid] for cid in case_ids},
                    "head_input_by_case": {cid: heads[cid] for cid in case_ids if cid in heads},
                    "feature_ids": torch.tensor(ids, dtype=torch.long),
                    "decoder_vectors": sae.W_dec[:, ids].contiguous(),
                    "decoder_bias": sae.b_dec.clone(),
                    "RD_directions": science.base.frozen_random_directions(),
                }
                validate_asset_anchors(asset, anchors, root=root)
                if skip_identical_l55(asset, anchors, reference55_configs, root=root):
                    status["layers"].append({"layer_zero_based": layer,
                                             "status": "skipped_identical_existing_L55_preset"})
                    continue
                asset_path, anchor_path = ("experiments/assets/" + name + suffix
                                           for suffix in (".json", ".pt"))
                raw = encoded(asset)
                buffer = io.BytesIO()
                torch.save(anchors, buffer)
                anchor_raw = buffer.getvalue()
                if (root / anchor_path).exists():
                    prior = (root / anchor_path).read_bytes()
                    if not tensor_tree_equal(torch.load(io.BytesIO(prior), map_location="cpu",
                                                        weights_only=True), anchors):
                        raise ValueError("Existing_own_layer_anchors_are_immutable")
                    anchor_raw = prior
                config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
                config_path = "experiments/configs/" + name + ".toml"
                proposed = {asset_path: raw, anchor_path: anchor_raw,
                            config_path: render_toml(config).encode()}
                for path, payload in proposed.items():
                    if (root / path).exists() and (root / path).read_bytes() != payload:
                        raise ValueError("Existing_own_layer_proposal_is_frozen")
                files.update(proposed)
                entry = job(name, config_path, science.LIMIT, timeout=2400,
                            dependencies=[source["run_name"] for source in bundle["source_runs"]])
                entry.update(expected_unique_inputs=4,
                             expected_condition_slots=len(
                                 science.base.planned_attempts(unit, banks)),
                             evaluation_role=science.ROLE, feature_selection_allowed=False,
                             layer_zero_based=layer, source_bundle_id=bundle["bundle_id"],
                             bank_scope=scope, stage="discovery_causal")
                entry["analysis"] = [{"argv": [base_builder.NATIVE_PYTHON, SCRIPT_PATH,
                    "--analyze-run", "{run_dir}", "--queue", base_builder.AUDIT_QUEUE,
                    "--state", base_builder.AUDIT_STATE], "timeout_seconds": 900}]
                jobs.append(entry)
                layer_count += 1
        del sae
        gc.collect()
        status["layers"].append({"layer_zero_based": layer,
                                 "status": "proposals_only" if layer_count else "no_target_bank",
                                 "proposals": layer_count})
    status.update(status="causal_proposals_only" if jobs else "waiting_or_no_target_bank",
                  proposals=len(jobs))
    return files, jobs, status


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """Original gates are replayed at the ACTUAL own layer; no tolerance relaxation."""
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    verify_scanner_link(asset, anchors, root=root)
    layer = asset["layer_zero_based"]
    manifest = values["artifact_manifest.json"]
    if (manifest.get("run_name") != asset["run_name"] or manifest.get("job") != science.JOB
            or type(manifest.get("job_returncode")) is not int or manifest["job_returncode"] != 0
            or manifest.get("remote_run_dir")
            != config["remote"]["output_root"] + "/" + asset["run_name"]):
        raise ValueError("Actual_own_layer_remote_job_identity_required")
    original_cases, original_rows, original_h0s, original_heads = source_cases(
        asset, root=root, plan=plan, state=state,
    )
    for case in asset["cases"]:
        cid = case["case_id"]
        if (not typed_equal(case, original_cases[cid])
                or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
                or not torch.equal(anchors["h0_by_case"][cid], original_h0s[cid])):
            raise ValueError("Original_own_layer_FULL_recipient_source_changed")
        if cid in anchors["head_input_by_case"] and not torch.equal(
                anchors["head_input_by_case"][cid], original_heads[cid]):
            raise ValueError("Original_available_native_head_input_changed")
    saved_anchors = torch.load(run / "artifacts/source_anchors.pt", map_location="cpu",
                               weights_only=True)
    if not tensor_tree_equal(saved_anchors, anchors):
        raise ValueError("Archived_actual_own_layer_source_anchors_changed")
    for key, expected in (("config_snapshot.json", config), ("original_cohort.json", asset),
                          ("case_metadata.json", asset["cases"])):
        if not typed_equal(values[key], expected):
            raise ValueError("Actual_own_layer_case_or_recipe_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (*asset["source_code_sha256"], config["provenance"]["cohort_path"],
                     config["provenance"]["anchor_path"]):
            if (archive.namelist().count(path) != 1
                    or archive.read(path) != (root / path).read_bytes()):
                raise ValueError("Exact_uploaded_own_layer_source_and_inputs_required")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.base.planned_attempts(asset["cases"], asset["banks"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [
            (a["case_id"], a["arm"]) for a in expected_attempts]:
        raise ValueError("Exact_four_input_own_layer_condition_matrix_required")
    row_keys = {(row["case_id"], row["arm"]) for row in rows}
    if (len(row_keys) != len(rows) or row_keys != {(a["case_id"], a["arm"])
                                                for a in attempts if a["status"] == "completed"}):
        raise ValueError("One_actual_generation_per_available_condition_required")
    for key, expected in (("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
                          ("responses.json", [r for r in rows if r["arm"] != "baseline"])):
        if not typed_equal(values[key], expected):
            raise ValueError("Exact_own_layer_ledger_partitions_required")
    tensors = {name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu",
                               weights_only=True)
               for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")}
    keys = {row["condition_key"] for row in rows}
    if any(set(tensors[key]) != keys for key in (
            "captured_states", "applied_states", "head_inputs")):
        raise ValueError("Actual_own_layer_every_generation_tensor_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        pin = asset["sae_checkpoint_receipt"]
        checkpoint = hf_hub_download(pin["repo_id"], pin["filename"], revision=pin["revision"],
                                     local_files_only=True)
    sae, sae_receipt = own.load_local_layer_sae(checkpoint, layer, own.load_manifest(root))
    if not typed_equal(sae_receipt, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_own_layer_SAE_file_receipt_changed")
    directions = {fid: anchors["decoder_vectors"][:, i].contiguous()
                  for i, fid in enumerate(anchors["feature_ids"].tolist())}
    if any(not torch.equal(direction, sae.W_dec[:, fid]) for fid, direction in directions.items()):
        raise ValueError("Actual_own_layer_decoder_column_changed")
    lookup = {(row["case_id"], row["arm"]): row for row in rows}
    cases = {case["case_id"]: case for case in asset["cases"]}
    geometries = values["control_receipts.json"]
    if any(set(value) != set(cases) for value in (
            values["sparse_activations.json"], geometries, tensors["frozen_posts"])):
        raise ValueError("Every_current_recipient_encoding_and_geometry_required")
    for cid in cases:
        initial = tensors["captured_states"][cid + ":baseline"]
        science.base.verify_baseline(
            lookup[cid, "baseline"], {"h0": initial,
            "head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset["source_OFF_rows"][cid], anchors["h0_by_case"][cid],
            anchors["head_input_by_case"].get(cid),
        )
        encoding = own.canonical_layer_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_current_recipient_own_layer_encoding_changed")
        posts, receipts = science.base.make_posts(initial, encoding, asset["banks"], directions,
                                                 anchors["RD_directions"])
        if (not tensor_tree_equal(posts, tensors["frozen_posts"][cid])
                or not typed_equal(receipts, geometries[cid])):
            raise ValueError("Actual_own_layer_BF16_posts_or_RD_norm_receipts_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            expected = (
                "completed" if arm == "baseline" or receipts[arm]["available"] else "unavailable")
            if attempt["status"] != expected or (arm != "baseline" and not typed_equal(
                    attempt["control_geometry"], receipts[arm])):
                raise ValueError("Unavailable_noop_denominators_or_RD_geometry_changed")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        if key != cid + ":" + arm:
            raise ValueError("Exact_actual_condition_tensor_key_required")
        # The frozen SOURCE case is checked separately above. Only the declared
        # execution-role field changes in the causal row, never its user text/gold.
        causal_case = {**cases[cid], "evaluation_role": science.ROLE}
        audit_row(row, causal_case, config,
                  {"head_input": tensors["head_inputs"][key], "residuals": {}},
                  {cid + "::OFF": row["prompt_token_ids"]})
        h0, actual = tensors["captured_states"][key], tensors["applied_states"][key]
        expected = tensors["captured_states"][cid + ":baseline"] if arm == "baseline" else tensors[
            "frozen_posts"][cid][arm]
        if (not torch.equal(h0, tensors["captured_states"][cid + ":baseline"])
                or not torch.equal(actual, expected)):
            raise ValueError("Actual_own_layer_prefill_h0_and_physical_post_changed")
        for field, value in (
            ("layer_zero_based", layer),
            ("module_path", science.base.native.native.BLOCK.format(layer=layer)),
            ("token_position", "last_actual_native_prefill_token"),
            ("h0_sha256", tensor_digest(h0)), ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.base.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1), ("applied_prefill_capture_count", 1),
            ("evaluation_role", science.ROLE), ("generation_reused_noop", False),
            ("generation_calls", 1), ("seed", 42), ("enable_thinking", False),
        ):
            if not typed_equal(row.get(field), value):
                raise ValueError("Actual_own_layer_typed_physical_receipt_changed")
        identity_fields = (
            "raw_text", "generated_token_ids", "prompt_token_ids", "first_head_logits")
        if arm == "identity" and (
                any(not typed_equal(row[field], lookup[cid, "baseline"][field])
                    for field in identity_fields)
                or not torch.equal(tensors["head_inputs"][key],
                                   tensors["head_inputs"][cid + ":baseline"])):
            raise ValueError("Actual_identity_output_or_head_input_changed")
        if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[cid][arm]):
            raise ValueError("Actual_row_own_layer_control_geometry_changed")
    runtime = values["runtime.json"]
    base_builder.verify_source_model(values["model_proof.json"], asset)
    if (not typed_equal(runtime["model_proof"], values["model_proof.json"])
            or not typed_equal(runtime.get("layer_zero_based"), layer)
            or runtime.get("encoder_algorithm") != asset["encoder_algorithm"]
            or not typed_equal(runtime.get("encoder_protocol"), asset["encoder_protocol"])
            or runtime.get("head_precision_cross_performed") is not False):
        raise ValueError("Actual_own_layer_runtime_model_encoder_policy_changed")
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if (not typed_equal(initial, final) or initial.get("head_dtype") != "torch.bfloat16"
            or (asset["source_named_weight_snapshot"] is not None
                and not typed_equal(initial, asset["source_named_weight_snapshot"]))
            or runtime["restoration"].get("passed") is not True
            or not typed_equal(runtime["restoration"].get("snapshot"), initial)
            or runtime.get("failure") is not None):
        raise ValueError("Exact_native_whole_named_weight_continuity_and_restoration_required")
    complete = values["progress.json"].get("stage") == "complete"
    summary = science.evaluate(rows, attempts, asset, completed=complete, identity=True,
                               source=True, weights=True, restoration=True)
    if not typed_equal(summary, values["summary.json"]) or not summary["causal_protocol_gate"]:
        raise ValueError("FULL_own_layer_causal_recount_failed")
    progress = values["progress.json"]
    if (not typed_equal(progress.get("completed"), len(attempts))
            or not typed_equal(progress.get("total"), len(attempts))
            or not typed_equal(receipt.get("baseline_rows"), 4)
            or not typed_equal(receipt.get("intervention_rows"), len(rows) - 4)):
        raise ValueError("FULL_actual_own_layer_matrix_denominator_changed")
    return {
        **summary, "status": "verified_FULL_own_layer_native_BF16_causal_development",
        "run_name": config["run"]["name"], "run_directory": run.relative_to(root).as_posix(),
        "run_dir": str(run), "job": science.JOB, "layer": layer,
        "archive_sha256": receipt["archive_sha256"], "artifact_file_sha256": hashes,
        "bundle_id": asset["bundle_id"], "case_ids_tested": sorted(cases),
        "counts": {"cases": 4, "baselines": 4, "interventions": len(rows) - 4,
                   "planned_conditions": len(attempts),
                   "unavailable": summary["n_unavailable_conditions"]},
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--checkpoint", action="append", default=[], help="LAYER=existing_path")
    parser.add_argument("--layers", nargs="+", type=int, default=[47, 63])
    parser.add_argument("--reference55-config", action="append", default=[])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    parser.add_argument("--audit-run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    paths = {}
    for value in args.checkpoint:
        key, separator, path = value.partition("=")
        if not separator or int(key) in paths:
            parser.error("Unique LAYER=PATH checkpoints required")
        paths[int(key)] = path
    if args.audit_run or args.analyze_run:
        run = args.audit_run or args.analyze_run
        config = tomllib.loads((run / "config.toml").read_text())
        layer = config["probe"]["layer_zero_based"]
        proof = audit_run(run, checkpoint=paths.get(layer), plan=plan, state=state)
        if args.analyze_run:
            atomic_json(run / "analysis.json", proof)
        print(json.dumps(proof, ensure_ascii=False))
        return
    if args.bundle_dir is None:
        print(json.dumps({"status": "waiting_multilayer_scanner", "proposals": 0,
                          "GPU_calls": 0, "queue_writes": 0}))
        return
    files, jobs, status = build_inputs(
        args.bundle_dir, checkpoint_paths=paths, layers=args.layers,
        reference55_configs=args.reference55_config, plan=plan, state=state,
    )
    proposal_path = (
        "experiments/plans/" + science.PREFIX + planner.digest(encoded(status))[:12] + ".json")
    if args.prepare and jobs:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(json.dumps({**status, "prepared": bool(args.prepare and jobs), "files": list(files),
                      "proposal_path": proposal_path if jobs else None}, ensure_ascii=False))


if __name__ == "__main__":
    main()

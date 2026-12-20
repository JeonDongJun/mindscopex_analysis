"""Pure generic pinned-file DISC causal proposals and strict FULL own-layer audits."""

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

from experiments.jobs import targeted_type_bank_generic_causal_v2 as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as core  # noqa: E402
from scripts import plan_targeted_feature_followups_recovered_20261007 as planner  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as base_builder  # noqa: E402
from scripts import prepare_targeted_type_bank_layer_causal_20261007 as own_builder  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

encoded = planner.encoded
JOB_PATH = "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
SCRIPT_PATH = "scripts/prepare_targeted_type_bank_generic_causal_v2_20261007.py"
WRAPPER_PATH = own_builder.WRAPPER_PATH
RECOVERED_PLANNER = "scripts/plan_targeted_feature_followups_recovered_20261007.py"
RECOVERED_SCANNER = "scripts/scan_targeted_type_features_recovered_20261007.py"
RECOVERED_AUDITOR = "scripts/audit_targeted_typepilot_family_recovery_20261007.py"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            RECOVERED_PLANNER,
            RECOVERED_SCANNER,
            RECOVERED_AUDITOR,
            *planner.SOURCE_CLOSURE,
            *own_builder.SOURCE_CLOSURE,
        )
    )
)
REQUIRED = own_builder.REQUIRED
ANCHOR_KEYS = own_builder.ANCHOR_KEYS
ASSET_PATH = "experiments/assets/targeted_type_expansion_20261007_v2.json"
ASSET_SHA = "8280beced209b5967d27298d8ad65d7cec470e862a3f0c9f762c89f8d48a9051"
OWN_JOB_SHA = "6651d21f4103be4359b792df28d2f45e5f3afb01731ef5869122f9dd8c87187e"
OWN_HELPER_SHA = "36924653364c9bb5e4fadcbad1d5fe8e186a533dd8dabd01e6cb2c2a3fd777db"
RECOVERY_PINS = {
    RECOVERED_PLANNER: "e95ac9d865e3b34995e38e6aea624ee79d4f80b0f487fae77c05111ea83f418a",
    RECOVERED_SCANNER: "352fb6881ea31a9093120627284c9405e26f9f5719701cec23d4051203439ad7",
    RECOVERED_AUDITOR: "5d63370216ac7c52629d121b89dade6edf30c45b252afbec14199397eabc8ff7",
}


def verify_frozen_support(root=ROOT):
    own_builder.verify_frozen_support(root)
    for path, expected in (
        (own_builder.JOB_PATH, OWN_JOB_SHA),
        (own_builder.SCRIPT_PATH, OWN_HELPER_SHA),
        *RECOVERY_PINS.items(),
    ):
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Frozen_native_own_layer_support_changed")


def execution_case(case, row):
    """Original source metadata stays intact; numeric scorer family is the type."""
    expected = {**case, "evaluation_role": science.ROLE}
    if "family" in case:
        if (
            type(case["family"]) is not str
            or not case["family"]
            or row.get("family") != case["primary_type"]
        ):
            raise ValueError("Exact_source_family_and_declared_scoring_type_required")
        expected["family"] = case["primary_type"]
    return expected


def recovered_source_cases(bundle, *, root=ROOT, plan=None, state=None):
    """Re-audit actual FULL source and select this layer's existing cache only."""
    layer = science.checked_layer(bundle["layer_zero_based"])
    cases, rows, h0s, heads = {}, {}, {}, {}
    for expected in bundle["source_runs"]:
        record, contents = planner.collect_source(
            expected["run_directory"],
            root=root,
            plan=plan,
            state=state,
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
            expected_hash = expected["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"][str(layer)]
            if tensor_digest(vector) != expected_hash:
                raise ValueError("Exact_own_layer_FULL_cached_h0_SHA_required")
            cases[cid], rows[cid], h0s[cid] = case, off[cid], vector.clone().contiguous()
            if generic:
                heads[cid] = cache[cid + "::OFF"]["head_input"].clone().contiguous()
    return cases, rows, h0s, heads


def verify_candidate_bundle(bundle, tensors, sae, sae_receipt, *, root=ROOT, plan=None, state=None):
    """No causal outcomes are read: replay only frozen DISC source bank construction."""
    layer = science.checked_layer(bundle["layer_zero_based"])
    if (
        not typed_equal(bundle["encoder_protocol"], own.encoder_protocol(layer, root=root))
        or bundle["encoder_algorithm"] != bundle["encoder_protocol"]["algorithm"]
        or not typed_equal(bundle["sae_checkpoint_receipt"], sae_receipt)
        or sae.layer != layer
    ):
        raise ValueError("Exact_own_layer_encoder_and_SAE_namespace_required")
    cases, rows, h0s, heads = recovered_source_cases(bundle, root=root, plan=plan, state=state)
    saved = tensors[bundle["tensor_bundle_key"]]
    fit_ids = set(bundle["fit_case_ids"])
    if (
        type(saved.get("layer_zero_based")) is not int
        or saved["layer_zero_based"] != layer
        or set(saved["h0_by_case"]) != fit_ids
        or not fit_ids <= cases.keys()
    ):
        raise ValueError("Exact_own_layer_DISC_fit_tensor_inventory_required")
    for cid in fit_ids:
        if not torch.equal(saved["h0_by_case"][cid], h0s[cid]):
            raise ValueError("Frozen_own_layer_DISC_h0_changed")
    recalculated = {cid: own.canonical_layer_encode(h0s[cid], sae) for cid in sorted(fit_ids)}
    if not typed_equal(recalculated, bundle["signed_topk50_encodings"]):
        raise ValueError("Frozen_own_layer_DISC_signed_encoding_changed")
    actual = planner.plan_runs(
        [r["run_directory"] for r in bundle["source_runs"]],
        root=root,
        plan=plan,
        state=state,
    )
    cohorts = [
        c
        for c in actual["cohorts"]
        if c["dataset_sha256"] == bundle["dataset_sha256"]
        and c["model_regime"]["key"] == bundle["model_regime"]["key"]
    ]
    if len(cohorts) != 1:
        raise ValueError("Unique_own_layer_FULL_source_model_regime_required")
    compiled = own.compile_layer_banks(cohorts[0]["paired_gates"], recalculated, layer)
    for bank in compiled["banks"]:
        bank["decoder_columns_sha256"] = core.tensor_sha(
            sae.W_dec[:, bank["feature_ids"]].contiguous()
        )
    if not typed_equal(compiled, bundle["selection"]):
        raise ValueError("Frozen_DISC_only_own_layer_bank_selection_changed")
    union = sorted({fid for bank in compiled["banks"] for fid in bank["feature_ids"]})
    if (
        saved["feature_ids"].dtype != torch.long
        or saved["feature_ids"].tolist() != union
        or not torch.equal(saved["decoder_vectors"], sae.W_dec[:, union].contiguous())
        or not torch.equal(saved["decoder_bias"], sae.b_dec)
        or tensor_digest(saved["decoder_vectors"]) != bundle["decoder_tensor_sha256"]
    ):
        raise ValueError("Exact_own_layer_selected_decoder_columns_required")
    return cases, rows, h0s, heads, recalculated


def verify_scanner_link(asset, anchors, *, root=ROOT):
    """Independently bind the submitted bank to its frozen DISC-only scanner output."""
    expected = asset["scanner_provenance"]
    report, tensors, receipt = base_builder.read_scanner_bundle(
        expected["scanner_directory"], root=root
    )
    if report is None or tensors is None or not typed_equal(receipt, expected):
        raise ValueError("Original_immutable_multilayer_scanner_receipt_required")
    matches = [b for b in report["bundles"] if b["bundle_id"] == asset["bundle_id"]]
    if len(matches) != 1:
        raise ValueError("Unique_original_own_layer_scanner_bundle_required")
    bundle = matches[0]
    for key, value in (
        ("layer_zero_based", asset["layer_zero_based"]),
        ("encoder_protocol", asset["encoder_protocol"]),
        ("model_regime", asset["source_model_regime"]),
        ("native_named_weight_snapshot", asset["source_named_weight_snapshot"]),
        ("source_runs", asset["source_runs"]),
    ):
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
    if not torch.equal(
        prior["decoder_vectors"][:, indices].contiguous(), anchors["decoder_vectors"]
    ):
        raise ValueError("Original_own_layer_scanner_decoder_columns_changed")
    return True


def require_complete_generic(bundle, cases=None, *, root=ROOT):
    if (
        bundle.get("all_cohort_cases_FULL_verified") is not True
        or bundle.get("asset_path") != ASSET_PATH
        or bundle.get("dataset_sha256") != ASSET_SHA
        or bundle.get("native_named_weight_snapshot") is not None
        or not bundle["model_regime"]["key"].startswith("snapshot_bytes:")
        or bundle["model_regime"].get("cross_regime_pooling_allowed") is not False
        or any(r.get("job") != planner.TARGETED_JOB for r in bundle["source_runs"])
    ):
        raise ValueError("Whole96_FULL_generic_pinned_file_source_only")
    raw = (Path(root) / ASSET_PATH).read_bytes()
    if core.file_sha(Path(root) / ASSET_PATH) != ASSET_SHA:
        raise ValueError("Frozen_typepilot96_asset_changed")
    whole = planner.validate_asset(json.loads(raw))
    if len(whole) != 96 or (cases is not None and set(cases) != set(whole)):
        raise ValueError("Whole96_FULL_inventory_required")
    if (
        len(bundle["source_runs"]) != 3
        or len({r["run_directory"] for r in bundle["source_runs"]}) != 3
    ):
        raise ValueError("Exactly_three_distinct_FULL_shards_required")
    return whole


def source_cases(bundle, *, root=ROOT, plan=None, state=None):
    if "model_regime" not in bundle:
        bundle = {
            **bundle,
            "model_regime": bundle["source_model_regime"],
            "native_named_weight_snapshot": bundle["source_named_weight_snapshot"],
        }
    require_complete_generic(bundle, root=root)
    cases, rows, h0s, heads = recovered_source_cases(
        bundle,
        root=root,
        plan=plan,
        state=state,
    )
    require_complete_generic(bundle, cases, root=root)
    if set(heads) != set(cases) or any(
        not isinstance(rows[cid].get("first_head_logits"), dict)
        or rows[cid].get("first_head_input_sha256") != tensor_digest(heads[cid])
        for cid in cases
    ):
        raise ValueError("Every_generic_native_head_and_firstlogit_required")
    for vector in heads.values():
        science.base.checked_vector(vector, torch.bfloat16)
    return cases, rows, h0s, heads


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = base_builder.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    config["probe"]["layer_zero_based"] = asset["layer_zero_based"]
    config["causal"].update(
        encoder_algorithm=asset["encoder_algorithm"],
        paired_CF_inputs=len(asset["cases"]),
        maximum_condition_slots=len(science.base.planned_attempts(asset["cases"], asset["banks"])),
        whole96_FULL_required=True,
        historical_named_snapshot_claimed=False,
        source_model_regime="generic_pinned_snapshot_bytes_native_consumed_unknown",
        metadata_family_protocol=science.FAMILY_PROTOCOL,
    )
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    layer = science.checked_layer(asset.get("layer_zero_based"))
    if (
        asset.get("evaluation_role") != science.ROLE
        or asset.get("metadata_family_protocol") != science.FAMILY_PROTOCOL
        or type(asset.get("alpha")) is not float
        or asset["alpha"] != science.ALPHA
        or asset.get("stage") != "discovery_causal"
        or asset.get("feature_selection_allowed") is not False
        or asset.get("heldout_reranking_allowed") is not False
        or asset.get("historical_named_snapshot_claimed") is not False
        or not typed_equal(asset["encoder_protocol"], own.encoder_protocol(layer, root=root))
        or asset["encoder_algorithm"] != asset["encoder_protocol"]["algorithm"]
        or asset["source_named_weight_snapshot"] is not None
    ):
        raise ValueError("Frozen_generic_DISC_native_protocol_required")
    if (
        asset.get("whole96_FULL_required") is not True
        or asset.get("all_cohort_cases_FULL_verified") is not True
        or asset.get("asset_path") != ASSET_PATH
        or asset.get("dataset_sha256") != ASSET_SHA
        or not asset["source_model_regime"]["key"].startswith("snapshot_bytes:")
        or asset["source_model_regime"].get("cross_regime_pooling_allowed") is not False
        or len(asset["source_runs"]) != 3
        or any(row.get("job") != planner.TARGETED_JOB for row in asset["source_runs"])
        or len({row["run_directory"] for row in asset["source_runs"]}) != 3
    ):
        raise ValueError("Exact_whole96_generic_pinned_file_regime_required")
    cases = asset["cases"]
    if not 0 < len(cases) <= science.base.MAX_INPUTS or len({c["case_id"] for c in cases}) != len(
        cases
    ):
        raise ValueError("Bounded_unique_whole_pair_units_required")
    pairs = sorted({c["pair_id"] for c in cases})
    if not typed_equal(pairs, asset["tested_pair_ids"]):
        raise ValueError("Exact_chunk_pair_inventory_required")
    for pid in pairs:
        unit = [c for c in cases if c["pair_id"] == pid]
        if (
            len(unit) != 3
            or {c["condition"] for c in unit} != {"trap", "clean", "counterfactual"}
            or any(
                c["split"]
                != ("discovery" if c["condition"] in {"trap", "clean"} else "safety_only")
                for c in unit
            )
        ):
            raise ValueError("DISC_trap_clean_one_safety_CF_required")
    banks = science.base.bank_arms(asset["banks"])
    for bank in banks.values():
        if (
            type(bank.get("layer_zero_based")) is not int
            or bank["layer_zero_based"] != layer
            or not bank["bank_id"].startswith(f"L{layer}_")
            or bank.get("feature_IDs_copied_from_other_layer") is not False
            or not set(pairs) <= set(bank["eligible_pair_ids"])
            or bank.get("primary_type") != asset["primary_type"]
            or bank.get("gate") != asset["behavior_gate"]
            or bank.get("scope") != asset["bank_scope"]
            or any(type(fid) is not int or not 0 <= fid < 81920 for fid in bank["feature_ids"])
        ):
            raise ValueError("Own_layer_frozen_bank_namespace_or_eligibility_changed")
    if any(case["primary_type"] != asset["primary_type"] for case in cases):
        raise ValueError("Whole_pair_type_must_match_its_frozen_bank_group")
    if (
        set(anchors) != ANCHOR_KEYS
        or type(anchors["layer_zero_based"]) is not int
        or anchors["layer_zero_based"] != layer
    ):
        raise ValueError("Exact_generic_anchor_inventory_required")
    ids = sorted({fid for bank in asset["banks"] for fid in bank["feature_ids"]})
    if (
        anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or anchors["decoder_vectors"].dtype != torch.float32
        or anchors["decoder_vectors"].shape != (5120, len(ids))
        or not bool(torch.isfinite(anchors["decoder_vectors"]).all())
        or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]
    ):
        raise ValueError("Own_layer_decoder_coordinates_or_SHA_changed")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    case_ids = {c["case_id"] for c in cases}
    if (
        set(anchors["h0_by_case"]) != case_ids
        or set(asset["source_OFF_rows"]) != case_ids
        or set(asset["source_h0_sha256"]) != case_ids
        or set(anchors["head_input_by_case"]) != case_ids
        or set(anchors["RD_directions"]) != set(science.SEEDS)
    ):
        raise ValueError("Every_generic_raw_h0_head_and_RD_seed_required")
    for cid in case_ids:
        h0, head = anchors["h0_by_case"][cid], anchors["head_input_by_case"][cid]
        science.base.checked_vector(h0, torch.bfloat16)
        science.base.checked_vector(head, torch.bfloat16)
        if (
            tensor_digest(h0) != asset["source_h0_sha256"][cid]
            or tensor_digest(head) != asset["source_OFF_rows"][cid].get("first_head_input_sha256")
            or type(asset["source_OFF_rows"][cid].get("first_head_logits")) is not dict
        ):
            raise ValueError("Source_actual_h0_head_firstlogit_SHA_required")
    if not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions()):
        raise ValueError("Exact_frozen_RD_bytes_required")
    pin = asset["sae_checkpoint_receipt"]
    manifest = own.load_manifest(root)
    entry = next(r for r in manifest["layers"] if r["layer"] == layer)
    for key, expected in (
        ("repo_id", manifest["repo_id"]),
        ("revision", manifest["revision"]),
        ("filename", entry["filename"]),
        ("file_sha256", entry["lfs_sha256"]),
        ("layer_zero_based", layer),
    ):
        if not typed_equal(pin.get(key), expected):
            raise ValueError("Actual_own_layer_official_SAE_pin_required")
    fit = {c["case_id"] for c in cases if c["condition"] in {"trap", "clean"}}
    if set(asset["source_fit_encodings"]) != fit:
        raise ValueError("Chunk_DISC_only_encoding_inventory_required")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    verify_frozen_support(root)
    p = config["provenance"]
    raw, anchor_raw = ((Path(root) / p[key]).read_bytes() for key in ("cohort_path", "anchor_path"))
    if (
        planner.digest(raw) != p["cohort_sha256"]
        or planner.digest(anchor_raw) != p["anchor_sha256"]
    ):
        raise ValueError("Frozen_generic_inputs_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], anchor_raw)
    ):
        raise ValueError("Exact_generic_causal_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Complete_frozen_generic_source_closure_required")
    for path, expected in asset["source_code_sha256"].items():
        if core.file_sha(Path(root) / path) != expected:
            raise ValueError("Generic_algorithm_source_SHA_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def build_inputs(
    bundle_dir, *, checkpoint_paths=None, layers=(47, 55, 63), root=ROOT, plan=None, state=None
):
    """Default PURE bytes; no partial source, queue writes, outcomes or model runs."""
    root = Path(root).resolve()
    requested = own.checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if set(paths) - set(requested):
        raise ValueError("Unrequested_checkpoint_layer")
    verify_frozen_support(root)
    report, tensors, receipt = base_builder.read_scanner_bundle(bundle_dir, root=root)
    status = {
        "status": "waiting_complete_generic_scanner",
        "proposals": 0,
        "layers": [],
        "GPU_calls": 0,
        "queue_writes": 0,
        "scanner_provenance": receipt,
    }
    if report is None or tensors is None:
        return {}, [], status
    files, proposals = {}, []
    model_manifest = json.loads((root / base_builder.MODEL_MANIFEST_PATH).read_bytes())["models"][
        core.MODEL
    ]
    code_sha = {path: core.file_sha(root / path) for path in SOURCE_CLOSURE}
    manifest = own.load_manifest(root)
    for layer in requested:
        bundles = [
            b
            for b in report["bundles"]
            if b.get("layer_zero_based") == layer and b.get("asset_path") == ASSET_PATH
        ]
        for bundle in bundles:
            if bundle.get("all_cohort_cases_FULL_verified") is not True:
                status["layers"].append(
                    {"layer_zero_based": layer, "status": "waiting_whole96_FULL"}
                )
                continue
            if not bundle["selection"]["banks"]:
                continue
            if layer not in paths or not Path(paths[layer]).is_file():
                status["layers"].append(
                    {"layer_zero_based": layer, "status": "waiting_existing_own_layer_SAE"}
                )
                continue
            require_complete_generic(bundle, root=root)
            sae, sae_receipt = own.load_local_layer_sae(paths[layer], layer, manifest)
            cases, rows, h0s, heads, encodings = verify_candidate_bundle(
                bundle, tensors, sae, sae_receipt, root=root, plan=plan, state=state
            )
            require_complete_generic(bundle, cases, root=root)
            source_cases(bundle, root=root, plan=plan, state=state)
            for (kind, gate, scope), banks in sorted(base_builder.candidate_groups(bundle).items()):
                eligible = sorted({pid for b in banks for pid in b["eligible_pair_ids"]})
                units = base_builder.pair_units(cases, eligible, split="discovery")
                for index, chunk in enumerate(base_builder.chunk_units(units), 1):
                    key = planner.digest(
                        encoded(
                            [bundle["bundle_id"], receipt["manifest_sha256"], kind, gate, eligible]
                        )
                    )[:12]
                    name = science.PREFIX + f"L{layer}_" + key + f"_c{index:02d}"
                    ids = sorted({fid for b in banks for fid in b["feature_ids"]})
                    cids = [c["case_id"] for c in chunk]
                    fit = {
                        cid: encodings[cid]
                        for cid in cids
                        if cases[cid]["condition"] in {"trap", "clean"}
                    }
                    asset = {
                        "schema_version": 1,
                        "run_name": name,
                        "evaluation_role": science.ROLE,
                        "metadata_family_protocol": science.FAMILY_PROTOCOL,
                        "stage": "discovery_causal",
                        "layer_zero_based": layer,
                        "bundle_id": bundle["bundle_id"],
                        "banks": banks,
                        "bank_scope": scope,
                        "primary_type": kind,
                        "behavior_gate": gate,
                        "alpha": science.ALPHA,
                        "encoder_algorithm": bundle["encoder_algorithm"],
                        "encoder_protocol": bundle["encoder_protocol"],
                        "cases": chunk,
                        "source_OFF_rows": {cid: rows[cid] for cid in cids},
                        "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in cids},
                        "source_fit_encodings": fit,
                        "source_model_regime": bundle["model_regime"],
                        "source_named_weight_snapshot": None,
                        "historical_named_snapshot_claimed": False,
                        "model_manifest": model_manifest,
                        "sae_checkpoint_receipt": sae_receipt,
                        "decoder_sha256": tensor_digest(sae.W_dec[:, ids].contiguous()),
                        "source_code_sha256": code_sha,
                        "scanner_provenance": receipt,
                        "source_runs": bundle["source_runs"],
                        "original_DISC_pair_ids": eligible,
                        "tested_pair_ids": sorted({c["pair_id"] for c in chunk}),
                        "feature_selection_allowed": False,
                        "heldout_reranking_allowed": False,
                        "whole96_FULL_required": True,
                        "interpretation_limit": science.LIMIT,
                        "all_cohort_cases_FULL_verified": True,
                        "dataset_sha256": bundle["dataset_sha256"],
                        "asset_path": bundle["asset_path"],
                    }
                    anchors = {
                        "layer_zero_based": layer,
                        "h0_by_case": {cid: h0s[cid] for cid in cids},
                        "head_input_by_case": {cid: heads[cid] for cid in cids},
                        "feature_ids": torch.tensor(ids, dtype=torch.long),
                        "decoder_vectors": sae.W_dec[:, ids].contiguous(),
                        "decoder_bias": sae.b_dec.clone(),
                        "RD_directions": science.base.frozen_random_directions(),
                    }
                    validate_asset_anchors(asset, anchors, root=root)
                    ap, pp = ("experiments/assets/" + name + s for s in (".json", ".pt"))
                    raw = encoded(asset)
                    buffer = io.BytesIO()
                    torch.save(anchors, buffer)
                    pt = buffer.getvalue()
                    if (root / pp).exists():
                        previous = (root / pp).read_bytes()
                        if not tensor_tree_equal(
                            torch.load(io.BytesIO(previous), map_location="cpu", weights_only=True),
                            anchors,
                        ):
                            raise ValueError("Existing_generic_anchor_is_immutable")
                        pt = previous
                    config = config_for(asset, ap, raw, pp, pt)
                    cp = "experiments/configs/" + name + ".toml"
                    proposed = {ap: raw, pp: pt, cp: render_toml(config).encode()}
                    for path, payload in proposed.items():
                        if (root / path).exists() and (root / path).read_bytes() != payload:
                            raise ValueError("Existing_generic_proposal_is_immutable")
                    files.update(proposed)
                    entry = job(
                        name,
                        cp,
                        science.LIMIT,
                        timeout=3600,
                    )
                    entry.update(
                        original_source_job_ids=[r["run_name"] for r in bundle["source_runs"]],
                        source_full_preconditions_validated_at_prepare=True,
                        original_failed_workflow_not_promoted=True,
                        source_completion_authority="corrected_FULL_scientific_source_audit",
                        expected_unique_inputs=len(chunk),
                        expected_condition_slots=len(science.base.planned_attempts(chunk, banks)),
                        evaluation_role=science.ROLE,
                        feature_selection_allowed=False,
                        layer_zero_based=layer,
                        stage="discovery_causal",
                        source_model_regime_key=bundle["model_regime"]["key"],
                    )
                    entry["analysis"] = [
                        {
                            "argv": [
                                base_builder.NATIVE_PYTHON,
                                SCRIPT_PATH,
                                "--analyze-run",
                                "{run_dir}",
                                "--queue",
                                base_builder.AUDIT_QUEUE,
                                "--state",
                                base_builder.AUDIT_STATE,
                            ],
                            "timeout_seconds": 900,
                        }
                    ]
                    proposals.append(entry)
            del sae
            gc.collect()
    status.update(
        status="generic_DISC_proposals_only" if proposals else status["status"],
        proposals=len(proposals),
        unique_input_conditions=sum(j["expected_condition_slots"] for j in proposals),
    )
    return files, proposals, status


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
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or type(manifest.get("job_returncode")) is not int
        or manifest["job_returncode"] != 0
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_own_layer_remote_job_identity_required")
    original_cases, original_rows, original_h0s, original_heads = source_cases(
        asset,
        root=root,
        plan=plan,
        state=state,
    )
    for case in asset["cases"]:
        cid = case["case_id"]
        if (
            not typed_equal(case, original_cases[cid])
            or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
            or not torch.equal(anchors["h0_by_case"][cid], original_h0s[cid])
        ):
            raise ValueError("Original_own_layer_FULL_recipient_source_changed")
        if cid in anchors["head_input_by_case"] and not torch.equal(
            anchors["head_input_by_case"][cid], original_heads[cid]
        ):
            raise ValueError("Original_available_native_head_input_changed")
    saved_anchors = torch.load(
        run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True
    )
    if not tensor_tree_equal(saved_anchors, anchors):
        raise ValueError("Archived_actual_own_layer_source_anchors_changed")
    for key, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[key], expected):
            raise ValueError("Actual_own_layer_case_or_recipe_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        config_path = "experiments/configs/" + asset["run_name"] + ".toml"
        if (
            archive.testzip() is not None
            or len(archive.namelist()) != len(set(archive.namelist()))
            or archive.namelist().count(config_path) != 1
            or archive.read(config_path) != (run / "config.toml").read_bytes()
        ):
            raise ValueError("Exact_uploaded_generic_config_and_unique_ZIP_required")
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Exact_uploaded_own_layer_source_and_inputs_required")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.base.planned_attempts(asset["cases"], asset["banks"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in expected_attempts
    ]:
        raise ValueError("Exact_four_input_own_layer_condition_matrix_required")
    row_keys = {(row["case_id"], row["arm"]) for row in rows}
    if len(row_keys) != len(rows) or row_keys != {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] in {"completed", "aliased"}
    }:
        raise ValueError("One_actual_generation_per_available_condition_required")
    for key, expected in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[key], expected):
            raise ValueError("Exact_own_layer_ledger_partitions_required")
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    keys = {row["condition_key"] for row in rows}
    if any(
        set(tensors[key]) != keys for key in ("captured_states", "applied_states", "head_inputs")
    ):
        raise ValueError("Actual_own_layer_every_generation_tensor_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        pin = asset["sae_checkpoint_receipt"]
        checkpoint = hf_hub_download(
            pin["repo_id"], pin["filename"], revision=pin["revision"], local_files_only=True
        )
    sae, sae_receipt = own.load_local_layer_sae(checkpoint, layer, own.load_manifest(root))
    if not typed_equal(sae_receipt, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_own_layer_SAE_file_receipt_changed")
    report, bundle_tensors, scanner_receipt = base_builder.read_scanner_bundle(
        asset["scanner_provenance"]["scanner_directory"],
        root=root,
    )
    if not typed_equal(scanner_receipt, asset["scanner_provenance"]):
        raise ValueError("Frozen_scanner_provenance_changed")
    matches = [b for b in report["bundles"] if b["bundle_id"] == asset["bundle_id"]]
    if len(matches) != 1:
        raise ValueError("Unique_actual_scanner_bundle_required")
    verify_candidate_bundle(
        matches[0], bundle_tensors, sae, sae_receipt, root=root, plan=plan, state=state
    )
    directions = {
        fid: anchors["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(anchors["feature_ids"].tolist())
    }
    if any(not torch.equal(direction, sae.W_dec[:, fid]) for fid, direction in directions.items()):
        raise ValueError("Actual_own_layer_decoder_column_changed")
    lookup = {(row["case_id"], row["arm"]): row for row in rows}
    cases = {case["case_id"]: case for case in asset["cases"]}
    geometries = values["control_receipts.json"]
    if any(
        set(value) != set(cases)
        for value in (values["sparse_activations.json"], geometries, tensors["frozen_posts"])
    ):
        raise ValueError("Every_current_recipient_encoding_and_geometry_required")
    for cid in cases:
        initial = tensors["captured_states"][cid + ":baseline"]
        science.base.verify_baseline(
            lookup[cid, "baseline"],
            {"h0": initial, "head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset["source_OFF_rows"][cid],
            anchors["h0_by_case"][cid],
            anchors["head_input_by_case"].get(cid),
        )
        encoding = own.canonical_layer_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_current_recipient_own_layer_encoding_changed")
        posts, receipts = science.base.make_posts(
            initial, encoding, asset["banks"], directions, anchors["RD_directions"]
        )
        if not tensor_tree_equal(posts, tensors["frozen_posts"][cid]) or not typed_equal(
            receipts, geometries[cid]
        ):
            raise ValueError("Actual_own_layer_BF16_posts_or_RD_norm_receipts_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            if arm == "baseline":
                expected = "completed"
            elif not receipts[arm]["available"]:
                expected = "unavailable"
            elif arm == "identity":
                expected = "completed"
            else:
                before = [a["arm"] for a in attempts if a["case_id"] == cid][
                    : [a["arm"] for a in attempts if a["case_id"] == cid].index(arm)
                ]
                duplicate = next(
                    (
                        a
                        for a in before
                        if (cid, a) in lookup
                        and torch.equal(tensors["applied_states"][cid + ":" + a], posts[arm])
                    ),
                    None,
                )
                expected = "aliased" if duplicate is not None else "completed"
            if attempt["status"] != expected or (
                arm != "baseline" and not typed_equal(attempt["control_geometry"], receipts[arm])
            ):
                raise ValueError("Unavailable_noop_denominators_or_RD_geometry_changed")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        if not typed_equal(row.get("first_head_input_capture_count"), 1) or not typed_equal(
            row.get("first_head_logits", {}).get("capture_count"), 1
        ):
            raise ValueError("Typed_actual_first_head_capture_count_required")
        if key != cid + ":" + arm:
            raise ValueError("Exact_actual_condition_tensor_key_required")
        # The frozen SOURCE case is checked separately above. Only the declared
        # execution-role field changes in the causal row, never its user text/gold.
        causal_case = execution_case(cases[cid], row)
        attempt = next(a for a in attempts if (a["case_id"], a["arm"]) == (cid, arm))
        aliased = attempt["status"] == "aliased"
        if aliased:
            original_key = row.get("alias_of_condition_key")
            original = next((r for r in rows if r["condition_key"] == original_key), None)
            if (
                original is None
                or original["case_id"] != cid
                or original["generation_calls"] != 1
                or attempt.get("alias_of_condition_key") != original_key
                or row.get("alias_reason") != "identical_actual_BF16_physical_state"
            ):
                raise ValueError("Actual_physical_alias_source_generation_required")
            wanted = {
                **original,
                "arm": arm,
                "condition_key": key,
                "generation_calls": 0,
                "generation_reused_noop": True,
                "alias_of_condition_key": original_key,
                "alias_reason": "identical_actual_BF16_physical_state",
                "control_geometry": geometries[cid][arm],
            }
            if not typed_equal(row, wanted) or any(
                not torch.equal(tensors[k][key], tensors[k][original_key])
                for k in ("captured_states", "applied_states", "head_inputs")
            ):
                raise ValueError("Alias_must_equal_actual_generation_and_physical_state_exactly")
        else:
            audit_row(
                row,
                causal_case,
                config,
                {"head_input": tensors["head_inputs"][key], "residuals": {}},
                {cid + "::OFF": row["prompt_token_ids"]},
            )
        h0, actual = tensors["captured_states"][key], tensors["applied_states"][key]
        expected = (
            tensors["captured_states"][cid + ":baseline"]
            if arm == "baseline"
            else tensors["frozen_posts"][cid][arm]
        )
        if not torch.equal(h0, tensors["captured_states"][cid + ":baseline"]) or not torch.equal(
            actual, expected
        ):
            raise ValueError("Actual_own_layer_prefill_h0_and_physical_post_changed")
        for field, value in (
            ("layer_zero_based", layer),
            ("module_path", science.base.native.native.BLOCK.format(layer=layer)),
            ("token_position", "last_actual_native_prefill_token"),
            ("h0_sha256", tensor_digest(h0)),
            ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.base.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
            ("evaluation_role", science.ROLE),
            ("generation_reused_noop", aliased),
            ("generation_calls", 0 if aliased else 1),
            ("seed", 42),
            ("enable_thinking", False),
        ):
            if not typed_equal(row.get(field), value):
                raise ValueError("Actual_own_layer_typed_physical_receipt_changed")
        identity_fields = (
            "raw_text",
            "generated_token_ids",
            "prompt_token_ids",
            "first_head_logits",
        )
        if arm == "identity" and (
            any(
                not typed_equal(row[field], lookup[cid, "baseline"][field])
                for field in identity_fields
            )
            or not torch.equal(
                tensors["head_inputs"][key], tensors["head_inputs"][cid + ":baseline"]
            )
        ):
            raise ValueError("Actual_identity_output_or_head_input_changed")
        if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[cid][arm]):
            raise ValueError("Actual_row_own_layer_control_geometry_changed")
    runtime = values["runtime.json"]
    base_builder.verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("metadata_family_protocol") != science.FAMILY_PROTOCOL
        or not typed_equal(runtime.get("layer_zero_based"), layer)
        or runtime.get("encoder_algorithm") != asset["encoder_algorithm"]
        or not typed_equal(runtime.get("encoder_protocol"), asset["encoder_protocol"])
        or runtime.get("source_model_regime_key") != asset["source_model_regime"]["key"]
        or runtime.get("fresh_named_weights_continuity_scope")
        != "this_run_initial_to_final_not_historical"
        or runtime.get("source_named_weight_snapshot_available") is not False
        or runtime.get("head_precision_cross_performed") is not False
    ):
        raise ValueError("Actual_own_layer_runtime_model_encoder_policy_changed")
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if (
        not typed_equal(initial, final)
        or initial.get("head_dtype") != "torch.bfloat16"
        or (
            asset["source_named_weight_snapshot"] is not None
            and not typed_equal(initial, asset["source_named_weight_snapshot"])
        )
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(runtime["restoration"].get("snapshot"), initial)
        or runtime.get("failure") is not None
    ):
        raise ValueError("Exact_native_whole_named_weight_continuity_and_restoration_required")
    complete = values["progress.json"].get("stage") == "complete"
    summary = science.evaluate(
        rows,
        attempts,
        asset,
        completed=complete,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if not typed_equal(summary, values["summary.json"]) or not summary["causal_protocol_gate"]:
        raise ValueError("FULL_own_layer_causal_recount_failed")
    progress = values["progress.json"]
    if (
        not typed_equal(progress.get("completed"), len(attempts))
        or not typed_equal(progress.get("total"), len(attempts))
        or not typed_equal(receipt.get("baseline_rows"), len(cases))
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - len(cases))
    ):
        raise ValueError("FULL_actual_own_layer_matrix_denominator_changed")
    return {
        **summary,
        "status": "verified_FULL_generic_family_metadata_v2_native_BF16_causal_development",
        "run_name": config["run"]["name"],
        "run_directory": run.relative_to(root).as_posix(),
        "run_dir": str(run),
        "job": science.JOB,
        "layer": layer,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "bundle_id": asset["bundle_id"],
        "case_ids_tested": sorted(cases),
        "DISC_pair_ids_tested": asset["tested_pair_ids"],
        "counts": {
            "cases": len(cases),
            "baselines": len(cases),
            "interventions": summary["n_generated_conditions"] - len(cases),
            "planned_conditions": len(attempts),
            "unavailable": summary["n_unavailable_conditions"],
            "aliases": summary["n_aliased_conditions"],
        },
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LAYER=PATH")
    parser.add_argument("--layers", nargs="+", type=int, default=[47, 55, 63])
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--audit-run", type=Path)
    action.add_argument("--analyze-run", type=Path)
    parser.add_argument("--audit-checkpoint", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        run = args.audit_run or args.analyze_run
        proof = audit_run(run, checkpoint=args.audit_checkpoint, plan=plan, state=state)
        if args.analyze_run:
            atomic_json(run / "analysis.json", proof)
        print(json.dumps(proof, ensure_ascii=False))
        return
    if not args.bundle_dir:
        parser.error("--bundle-dir is required for pure proposals")
    paths = {}
    for value in args.checkpoint:
        key, path = value.split("=", 1)
        layer = int(key)
        if layer in paths:
            parser.error("duplicate checkpoint layer")
        paths[layer] = path
    files, jobs, status = build_inputs(
        args.bundle_dir, checkpoint_paths=paths, layers=args.layers, plan=plan, state=state
    )
    if args.prepare:
        for path, payload in files.items():
            save_fixed(ROOT / path, payload)
        if args.proposal_path:
            save_fixed(args.proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(json.dumps({**status, "files": list(files), "jobs": jobs, "prepared": args.prepare}))


if __name__ == "__main__":
    main()

"""Pure frozen J-sign-bank proposals and FULL CPU audits; no GPU or queue writes."""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_j_guided_bank_causal as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as scanner  # noqa: E402
from scripts import audit_targeted_sae_local_jacobian_20261007 as jacobian  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as source  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

planner = source.planner
encoded = planner.encoded
JOB_PATH = "experiments/jobs/targeted_j_guided_bank_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_j_guided_bank_causal_20261007.py"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            "experiments/jobs/targeted_type_bank_layer_causal.py",
            "scripts/scan_targeted_type_features_multilayer_20261007.py",
            "scripts/verify_targeted_27b_sae_layer_manifest_20261007.py",
            "experiments/assets/targeted_27b_sae_layer_manifest_20261007.json",
            "scripts/audit_targeted_sae_local_jacobian_20261007.py",
            "scripts/prepare_targeted_sae_local_jacobian_20261007.py",
            "src/mindscopex_analysis/native_local_jacobian.py",
            "experiments/jobs/targeted_sae_local_jacobian.py",
            *source.SOURCE_CLOSURE,
        )
    )
)
REQUIRED = source.REQUIRED
NATIVE_HELPER_SHA = "6651d21f4103be4359b792df28d2f45e5f3afb01731ef5869122f9dd8c87187e"
JACOBIAN_AUDITOR_SHA = "0483bf8de371e9759d8a995ebf2cdc7c67fb84cd35210d2fcaeca1616404722a"
DEFAULT_JACOBIAN_RUN = (
    "results/runs/20261007-010100_research_20261007_targeted_sae_local_jacobian_d3dff1447eb9"
)
DEFAULT_BASE_CONFIG = (
    "experiments/configs/research_20261007_targeted_type_bank_causal_db43fa26b898_c01.toml"
)
SELECTION_ROLE = "new_DISC_trap_local_derivative_sign_partition_of_frozen_activation_K24"
ANCHOR_KEYS = {
    "h0_by_case",
    "head_input_by_case",
    "feature_ids",
    "decoder_vectors",
    "decoder_bias",
    "RD_directions",
    "layer_zero_based",
}


def sign_selection(diagnostic, original_banks, trap_encoding, clean_encoding):
    """All original24 retained; sign partition only, never outcome ranking."""
    k24 = source.science.bank_arms(original_banks)["K24"]
    ids = k24["feature_ids"]
    if len(ids) != 24 or diagnostic["status"] != "local_diagnostic_available":
        raise ValueError("Available_native_DISC_gradient_and_original24_required")
    endpoint = diagnostic["endpoint"]
    if (
        endpoint.get("whole_answer_probability") is not False
        or endpoint["endpoints"]["observed_wrong"]["answer"] != "10"
        or endpoint["endpoints"]["correct"]["answer"] != "7"
        or endpoint["endpoints"]["designated_foil"]["answer"] != "3"
        or endpoint["endpoints"]["observed_wrong"]["first_token_id"]
        == endpoint["endpoints"]["correct"]["first_token_id"]
    ):
        raise ValueError("Observed_OTHER10_first_token_vs_gold7_not_foil3_required")
    features = {r["feature_id"]: r for r in diagnostic["attribution"]["features"]}
    if len(diagnostic["attribution"]["features"]) != 24 or set(features) != set(ids):
        raise ValueError("Exactly_original24_derivatives_required")
    trap = science.base.sparse_mapping(trap_encoding)
    clean = science.base.sparse_mapping(clean_encoding)
    helpful, opposite, evidence = [], [], []
    for fid in sorted(ids):
        row = features[fid]
        coefficient = float(trap.get(fid, 0.0))
        contrast = max(coefficient, 0.0) - max(float(clean.get(fid, 0.0)), 0.0)
        derivative = float(row["decoder_direction_derivative"])
        if (
            not all(math.isfinite(v) for v in (coefficient, contrast, derivative))
            or coefficient <= 0
            or contrast <= 0
            or derivative == 0
            or row["own_signed_topk_coefficient"] != coefficient
        ):
            raise ValueError("Original_positive_contrast_active_nonzero_sign_candidate_required")
        (helpful if derivative > 0 else opposite).append(fid)
        evidence.append(
            {
                "feature_id": fid,
                "trap_positive_coefficient": coefficient,
                "positive_trap_minus_clean_contrast": contrast,
                "trap_g_dot_decoder": derivative,
                "predicted_suppression_wrong_first_token_gap_sign": -1 if derivative > 0 else 1,
            }
        )
    banks = [
        {
            "arm": arm,
            "bank_id": "L55_" + arm,
            "feature_ids": members,
            "selection_role": SELECTION_ROLE,
            "layer_zero_based": 55,
            "eligible_pair_ids": [science.PAIR_ID],
            "feature_IDs_copied_from_other_layer": False,
        }
        for arm, members in ((science.HELPFUL, helpful), (science.OPPOSITE, opposite))
    ]
    science.bank_arms(banks)
    return {
        "selection_role": SELECTION_ROLE,
        "banks": banks,
        "original_K24_bank": copy.deepcopy(k24),
        "candidate_evidence": evidence,
        "endpoint": copy.deepcopy(endpoint),
        "original_banks_unchanged": True,
        "only_DISC_trap_derivatives_used": True,
        "CF_or_heldout_used_for_selection": False,
        "new_generated_intervention_outcomes_read": False,
        "feature_order": "ascending_ID_not_effect_magnitude",
        "alpha": science.ALPHA,
    }


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = source.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    config["provenance"]["J_selection_role"] = SELECTION_ROLE
    config["causal"].update(
        paired_CF_inputs=4,
        maximum_condition_slots=32,
        alpha_search_allowed=False,
        sign_bank_selection_fixed=True,
    )
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    if (
        asset.get("evaluation_role") != science.ROLE
        or asset.get("selection_role") != SELECTION_ROLE
        or type(asset.get("alpha")) is not float
        or asset["alpha"] != science.ALPHA
        or type(asset.get("layer_zero_based")) is not int
        or asset.get("layer_zero_based") != 55
        or asset.get("feature_selection_allowed") is not False
        or asset.get("heldout_reranking_allowed") is not False
        or asset.get("encoder_algorithm") != scanner.ALGORITHM
        or asset.get("original_activation_banks_unchanged") is not True
    ):
        raise ValueError("Prespecified_DISC_J_selection_recipe_required")
    cases = asset["cases"]
    if (
        len(cases) != 4
        or len({c["case_id"] for c in cases}) != 4
        or {c["pair_id"] for c in cases} != {science.PAIR_ID}
        or {c["condition"] for c in cases}
        != {"trap", "clean", "counterfactual_1", "counterfactual_2"}
        or any(
            c["split"] != ("discovery" if c["condition"] in {"trap", "clean"} else "safety_only")
            for c in cases
        )
    ):
        raise ValueError("Exact_transport02_DISC_pair_CF1_CF2_required")
    science.bank_arms(asset["banks"])
    if (
        set(anchors) != ANCHOR_KEYS
        or type(anchors["layer_zero_based"]) is not int
        or anchors["layer_zero_based"] != 55
    ):
        raise ValueError("Exact_J_source_anchor_inventory_required")
    ids = sorted({fid for bank in asset["banks"] for fid in bank["feature_ids"]})
    if (
        anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or anchors["decoder_vectors"].shape != (5120, 24)
        or anchors["decoder_vectors"].dtype != torch.float32
        or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]
    ):
        raise ValueError("Own_L55_original24_decoder_SHA_required")
    cids = {c["case_id"] for c in cases}
    if (
        set(anchors["h0_by_case"]) != cids
        or set(asset["source_OFF_rows"]) != cids
        or set(anchors["head_input_by_case"]) - cids
        or not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions())
    ):
        raise ValueError("Four_source_h0_and_prespecified_RD3_required")
    for cid, h0 in anchors["h0_by_case"].items():
        science.base.checked_vector(h0, torch.bfloat16)
        if tensor_digest(h0) != asset["source_h0_sha256"][cid]:
            raise ValueError("Exact_source_recipient_h0_SHA_required")
    pin = asset["sae_checkpoint_receipt"]
    for key, expected in (
        ("repo_id", scanner.SAE_REPO),
        ("revision", scanner.SAE_REVISION),
        ("file_sha256", scanner.SAE_FILE_SHA),
        ("filename", "layer55.sae.pt"),
        ("layer_zero_based", 55),
    ):
        if not typed_equal(pin.get(key), expected):
            raise ValueError("Exact_official_L55_pinned_SAE_namespace_required")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    for head in anchors["head_input_by_case"].values():
        science.base.checked_vector(head, torch.bfloat16)
    trap, clean = (
        next(c for c in cases if c["condition"] == condition)["case_id"]
        for condition in ("trap", "clean")
    )
    selected = sign_selection(
        asset["J_source_diagnostic"],
        asset["original_activation_banks"],
        asset["source_fit_encodings"][trap],
        asset["source_fit_encodings"][clean],
    )
    if not typed_equal(selected, asset["selection_receipt"]) or not typed_equal(
        selected["banks"], asset["banks"]
    ):
        raise ValueError("Frozen_before_generation_sign_partition_changed")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    p = config["provenance"]
    raw, raw_anchors = (
        (root / p["cohort_path"]).read_bytes(),
        (root / p["anchor_path"]).read_bytes(),
    )
    if (
        planner.digest(raw) != p["cohort_sha256"]
        or planner.digest(raw_anchors) != p["anchor_sha256"]
    ):
        raise ValueError("Frozen_J_guided_asset_or_anchor_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(raw_anchors), map_location="cpu", weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], raw_anchors)
    ):
        raise ValueError("Exact_native_J_guided_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE):
        raise ValueError("Complete_J_guided_source_closure_required")
    for path, expected in asset["source_code_sha256"].items():
        if scanner.file_sha(root / path) != expected:
            raise ValueError("Frozen_J_guided_source_closure_changed")
    if (
        scanner.file_sha(root / "experiments/jobs/targeted_type_bank_layer_causal.py")
        != NATIVE_HELPER_SHA
        or scanner.file_sha(root / "scripts/audit_targeted_sae_local_jacobian_20261007.py")
        != JACOBIAN_AUDITOR_SHA
    ):
        raise ValueError("Independently_reviewed_frozen_native_support_required")
    return validate_asset_anchors(asset, anchors, root=root)


def read_J_source(run_dir, *, root=ROOT, plan=None, state=None):
    proof = jacobian.audit_run(run_dir, root=root, plan=plan, state=state)
    run = planner.repository_run(run_dir, Path(root).resolve())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, anchors = jacobian.load_inputs(config, root=root)
    diagnostics = json.loads((run / "artifacts/diagnostics.json").read_bytes())
    trap = next(c for c in asset["cases"] if c["condition"] == "trap")["case_id"]
    diagnostic = next(r for r in diagnostics if r["case_id"] == trap)
    tensors = torch.load(run / "artifacts/probe_tensors.pt", map_location="cpu", weights_only=True)
    receipt = {
        "run_directory": run.relative_to(Path(root).resolve()).as_posix(),
        "archive_sha256": proof["archive_sha256"],
        "FULL_audit": proof,
        "diagnostics_sha256": scanner.file_sha(run / "artifacts/diagnostics.json"),
        "probe_tensors_sha256": scanner.file_sha(run / "artifacts/probe_tensors.pt"),
        "source_zip_sha256": scanner.file_sha(run / "source.zip"),
        "corrected_auditor_source_sha256": JACOBIAN_AUDITOR_SHA,
        "original_execution_repeated": False,
    }
    return receipt, asset, anchors, diagnostic, tensors


def verify_J_baseline(row, captured, asset, anchors):
    """A available measured Jacobian-source head is stricter than old missing head."""
    cid = row["case_id"]
    expected = asset["J_source_baselines"].get(cid)
    if expected is None:
        return "no_historical_J_source_for_fixed_CF"
    for field in ("raw_text", "prompt_token_ids", "generated_token_ids", "first_head_logits"):
        if not typed_equal(row[field], expected[field]):
            raise ValueError("Exact_measured_J_source_baseline_raw_tokens_head_required")
    if not torch.equal(captured["head_input"], anchors["head_input_by_case"][cid]):
        raise ValueError("Exact_measured_J_source_full_head_input_required")
    return "exact_available_J_source_baseline_replayed"


def verify_J_source(asset, anchors, *, root=ROOT, plan=None, state=None):
    receipt, old, original_anchors, diagnostic, tensors = read_J_source(
        asset["J_source"]["run_directory"], root=root, plan=plan, state=state
    )
    original_baselines = json.loads(
        (Path(root) / asset["J_source"]["run_directory"] / "artifacts/baselines.json").read_bytes()
    )
    if not typed_equal({r["case_id"]: r for r in original_baselines}, asset["J_source_baselines"]):
        raise ValueError("Exact_FULL_measured_J_source_baseline_rows_required")
    if (
        not typed_equal(receipt, asset["J_source"])
        or not typed_equal(diagnostic, asset["J_source_diagnostic"])
        or not typed_equal(old["banks"], asset["original_activation_banks"])
        or not torch.equal(anchors["decoder_vectors"], original_anchors["decoder_vectors"])
        or not torch.equal(anchors["feature_ids"], original_anchors["feature_ids"])
        or not typed_equal(
            old["source_named_weight_snapshot"], asset["source_named_weight_snapshot"]
        )
    ):
        raise ValueError("FULL_J_source_and_original_activation_bank_identity_changed")
    for case in old["cases"]:
        cid = case["case_id"]
        current = next(c for c in asset["cases"] if c["case_id"] == cid)
        if (
            not typed_equal(current, case)
            or not torch.equal(anchors["h0_by_case"][cid], original_anchors["h0_by_case"][cid])
            or not torch.equal(
                anchors["head_input_by_case"][cid], tensors[cid + ":identity"]["head_input"]
            )
        ):
            raise ValueError("Exact_J_source_DISC_prompt_h0_and_first_head_required")


def source_cases(asset, *, root=ROOT, plan=None, state=None):
    return source.source_cases(asset, root=root, plan=plan, state=state)


def build_inputs(
    *,
    root=ROOT,
    jacobian_run=DEFAULT_JACOBIAN_RUN,
    base_config=DEFAULT_BASE_CONFIG,
    plan=None,
    state=None,
):
    root = Path(root).resolve()
    receipt, jasset, janchors, diagnostic, tensors = read_J_source(
        jacobian_run, root=root, plan=plan, state=state
    )
    jbaselines = json.loads(
        (root / receipt["run_directory"] / "artifacts/baselines.json").read_bytes()
    )
    config_path = Path(base_config)
    config_path = config_path if config_path.is_absolute() else root / config_path
    base_config_value = tomllib.loads(config_path.read_text(encoding="utf8"))
    original, original_anchors = source.load_inputs(base_config_value, root=root)
    if (
        not typed_equal(original["banks"], jasset["banks"])
        or not typed_equal(
            original["source_named_weight_snapshot"], jasset["source_named_weight_snapshot"]
        )
        or not torch.equal(original_anchors["decoder_vectors"], janchors["decoder_vectors"])
        or not torch.equal(original_anchors["feature_ids"], janchors["feature_ids"])
    ):
        raise ValueError("Original_four_input_protocol_must_match_J_source_original24")
    cases, rows, h0s, heads = source_cases(original, root=root, plan=plan, state=state)
    for case in original["cases"]:
        cid = case["case_id"]
        if (
            not typed_equal(case, cases[cid])
            or not typed_equal(original["source_OFF_rows"][cid], rows[cid])
            or not torch.equal(original_anchors["h0_by_case"][cid], h0s[cid])
        ):
            raise ValueError("Original_transport02_FULL_four_recipient_source_changed")
    trap, clean = (
        next(c for c in original["cases"] if c["condition"] == condition)["case_id"]
        for condition in ("trap", "clean")
    )
    selection = sign_selection(
        diagnostic,
        jasset["banks"],
        original["source_fit_encodings"][trap],
        original["source_fit_encodings"][clean],
    )
    code_sha = {p: scanner.file_sha(root / p) for p in SOURCE_CLOSURE}
    name = (
        science.PREFIX
        + planner.digest(encoded([receipt["archive_sha256"], selection, code_sha]))[:12]
    )
    asset = {
        **copy.deepcopy(original),
        "run_name": name,
        "evaluation_role": science.ROLE,
        "layer_zero_based": 55,
        "banks": selection["banks"],
        "selection_receipt": selection,
        "selection_role": SELECTION_ROLE,
        "J_source": receipt,
        "J_source_diagnostic": diagnostic,
        "J_source_baselines": {r["case_id"]: r for r in jbaselines},
        "original_activation_banks": copy.deepcopy(jasset["banks"]),
        "original_activation_banks_unchanged": True,
        "original_four_input_config_path": config_path.relative_to(root).as_posix(),
        "original_four_input_config_sha256": scanner.file_sha(config_path),
        "encoder_protocol": {
            "algorithm": scanner.ALGORITHM,
            "layer_zero_based": 55,
            "accumulation_dtype": "torch.float64",
            "preactivation_dtype": "torch.float32",
            "source": "unchanged_original_L55_canonical_encoder",
        },
        "source_code_sha256": code_sha,
        "heldout_reranking_allowed": False,
        "interpretation_limit": science.LIMIT,
    }
    anchors = {
        **original_anchors,
        "layer_zero_based": 55,
        "head_input_by_case": dict(original_anchors["head_input_by_case"]),
    }
    for case in jasset["cases"]:
        cid = case["case_id"]
        anchors["head_input_by_case"][cid] = tensors[cid + ":identity"]["head_input"]
    validate_asset_anchors(asset, anchors, root=root)
    asset_path, anchor_path = ("experiments/assets/" + name + suffix for suffix in (".json", ".pt"))
    raw = encoded(asset)
    buffer = io.BytesIO()
    torch.save(anchors, buffer)
    anchor_raw = buffer.getvalue()
    if (root / anchor_path).exists():
        previous = (root / anchor_path).read_bytes()
        if not tensor_tree_equal(
            torch.load(io.BytesIO(previous), map_location="cpu", weights_only=True), anchors
        ):
            raise ValueError("Existing_J_guided_anchors_immutable")
        anchor_raw = previous
    config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
    config_file = "experiments/configs/" + name + ".toml"
    files = {asset_path: raw, anchor_path: anchor_raw, config_file: render_toml(config).encode()}
    for path, payload in files.items():
        if (root / path).exists() and (root / path).read_bytes() != payload:
            raise ValueError("Existing_J_guided_proposal_immutable")
    entry = job(
        name,
        config_file,
        science.LIMIT,
        timeout=3600,
        dependencies=[r["run_name"] for r in original["source_runs"]],
    )
    entry.update(
        expected_unique_inputs=4,
        expected_condition_slots=32,
        maximum_generation_calls=32,
        alias_identical_physical_states=True,
        evaluation_role=science.ROLE,
        selection_role=SELECTION_ROLE,
        feature_selection_allowed=False,
        layer_zero_based=55,
    )
    entry["analysis"] = [
        {
            "argv": [
                source.NATIVE_PYTHON,
                SCRIPT_PATH,
                "--analyze-run",
                "{run_dir}",
                "--queue",
                source.AUDIT_QUEUE,
                "--state",
                source.AUDIT_STATE,
            ],
            "timeout_seconds": 900,
        }
    ]
    return (
        files,
        [entry],
        {
            "status": "J_guided_SIGN_proposal_only",
            "proposals": 1,
            "unique_inputs": 4,
            "maximum_generation_calls": 32,
            "GPU_calls": 0,
            "queue_writes": 0,
            "helpful_features": 15,
            "opposite_features": 9,
            "selection_role": SELECTION_ROLE,
        },
    )


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """Original gates are replayed at the ACTUAL own layer; no tolerance relaxation."""
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, required=REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    layer = asset["layer_zero_based"]
    verify_J_source(asset, anchors, root=root, plan=plan, state=state)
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
        if cid in original_heads and not torch.equal(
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
    expected_attempts = science.planned_attempts(asset["cases"], asset["banks"])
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
    sae, sae_receipt = scanner.load_local_pinned_sae(checkpoint)
    if not typed_equal(sae_receipt, values["sae_checkpoint_receipt.json"]):
        raise ValueError("Actual_own_layer_SAE_file_receipt_changed")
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
        verify_J_baseline(
            lookup[cid, "baseline"],
            {"head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset,
            anchors,
        )
        encoding = scanner.canonical_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_current_recipient_own_layer_encoding_changed")
        posts, receipts = science.make_posts(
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
                    : science.ARMS.index(arm)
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
        if key != cid + ":" + arm:
            raise ValueError("Exact_actual_condition_tensor_key_required")
        # The frozen SOURCE case is checked separately above. Only the declared
        # execution-role field changes in the causal row, never its user text/gold.
        causal_case = {**cases[cid], "evaluation_role": science.ROLE}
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
    source.verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or not typed_equal(runtime.get("layer_zero_based"), layer)
        or runtime.get("encoder_algorithm") != asset["encoder_algorithm"]
        or not typed_equal(runtime.get("encoder_protocol"), asset["encoder_protocol"])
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
        or not typed_equal(receipt.get("baseline_rows"), 4)
        or not typed_equal(receipt.get("intervention_rows"), len(rows) - 4)
    ):
        raise ValueError("FULL_actual_own_layer_matrix_denominator_changed")
    return {
        **summary,
        "status": "verified_FULL_own_layer_native_BF16_causal_development",
        "run_name": config["run"]["name"],
        "run_directory": run.relative_to(root).as_posix(),
        "run_dir": str(run),
        "job": science.JOB,
        "layer": layer,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "bundle_id": asset["bundle_id"],
        "case_ids_tested": sorted(cases),
        "counts": {
            "cases": 4,
            "baselines": 4,
            "interventions": summary["n_generated_conditions"] - 4,
            "aliases": summary["n_aliased_conditions"],
            "planned_conditions": len(attempts),
            "unavailable": summary["n_unavailable_conditions"],
        },
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jacobian-run", default=DEFAULT_JACOBIAN_RUN)
    parser.add_argument("--base-config", default=DEFAULT_BASE_CONFIG)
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
            atomic_json(run / "analysis.json", proof)
        print(json.dumps(proof, ensure_ascii=False))
        return
    files, jobs, status = build_inputs(
        jacobian_run=args.jacobian_run, base_config=args.base_config, plan=plan, state=state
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

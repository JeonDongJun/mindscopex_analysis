"""Pure Opus precedence OFF-only SAE proposals and strict native FULL audits.

The old generic executor/auditor is pinned. Only its source boundary and bank-fit
authority are adapted here. Original failed workflow history remains unchanged.
"""

from __future__ import annotations

import argparse
import ast
import gc
import inspect
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_multimodel_behavior_v2 as source_job  # noqa: E402
from experiments.jobs import targeted_opus_precedence_off_causal_20261007 as science  # noqa: E402
from scripts import prepare_opus_common_budget_20261007 as budget  # noqa: E402
from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as frozen  # noqa: E402
from scripts import recover_opus_behavior_family_audit_20261007 as recovery  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_opus_precedence_off_causal_20261007.py"
SCRIPT_PATH = "scripts/prepare_opus_precedence_off_causal_20261007.py"
SOURCE_ID = "targeted_20261007_opus_type_v1_27b_c01"
SOURCE_RUN = "results/runs/20261007-090909_targeted_20261007_opus_type_v1_27b_c01"
BUDGET_RUN = "results/runs/20261007-194132_targeted_20261007_opus_common_on8192_27b_v1"
ASSET_PATH = "experiments/assets/opus_type_expansion_20261007_v2.json"
ASSET_SHA = "a86dbbe675aeaed408f93de748f57de0399cb5185c895c40279a8c6b42022d67"
LAYERS = (47, 55, 63)
SUPPORT_PINS = {
    science.FROZEN_JOB_PATH: science.FROZEN_JOB_SHA,
    "scripts/prepare_targeted_type_bank_generic_causal_v2_20261007.py": (
        "28e735b2d6306cb248fb5577b3a965b81e74d0b15942163c353b8fb8ed15d77f"
    ),
    "scripts/recover_opus_behavior_family_audit_20261007.py": (
        "ebf152312e69e893defa3d9de4249ec8a9521ed3e0822c2f279c9d83fcfeb1dd"
    ),
}
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            JOB_PATH,
            SCRIPT_PATH,
            ASSET_PATH,
            *SUPPORT_PINS,
            *frozen.SOURCE_CLOSURE,
            *budget.SOURCE_CLOSURE,
        )
    )
)
STATUS = "verified_FULL_Opus_precedence_OFF_only_own_layer_prefill_causal"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
core, own, planner = frozen.core, frozen.own, frozen.planner
base_builder, REQUIRED = frozen.base_builder, frozen.REQUIRED
encoded, digest = frozen.encoded, frozen.planner.digest
typed_equal, tensor_digest = frozen.typed_equal, frozen.tensor_digest
tensor_tree_equal, render_toml = frozen.tensor_tree_equal, frozen.render_toml
ANCHOR_KEYS = frozen.ANCHOR_KEYS


def verify_frozen_support(root=ROOT):
    frozen.verify_frozen_support(root)
    for path, wanted in SUPPORT_PINS.items():
        if core.file_sha(Path(root) / path) != wanted:
            raise ValueError("Frozen_Opus_OFF_causal_support_changed")
    if core.file_sha(Path(root) / ASSET_PATH) != ASSET_SHA:
        raise ValueError("Frozen_Opus45_source_dataset_changed")
    return True


def expected_ids():
    return {science.PAIR_ID + "__" + c for c in ("trap", "clean", "counterfactual")}


def verify_OFF_boundary(cases, rows):
    if (
        set(cases) != expected_ids()
        or set(rows) != expected_ids()
        or any(cases[cid]["pair_id"] != science.PAIR_ID for cid in cases)
    ):
        raise ValueError("Exactly_three_literal_precedence_inputs_required")
    for condition, answer, label, gold in (
        ("trap", "5", "lure", "10"),
        ("clean", "10", "correct", "10"),
        ("counterfactual", "5", "correct", "5"),
    ):
        cid = science.PAIR_ID + "__" + condition
        case, row = cases[cid], rows[cid]
        if (
            case["condition"] != condition
            or case["correct_answer"] != gold
            or case["family"] != "precedence_chain_vs_parallel_crews"
            or case["primary_type"] != "premise"
            or case["split"] != ("safety_only" if condition == "counterfactual" else "discovery")
            or row["enable_thinking"] is not False
            or row["valid_complete_answer"] is not True
            or row["answer_label"] != label
            or row["answer"].strip() != answer
        ):
            raise ValueError("Original_OFF5_clean10_CF5_boundary_changed")
    return True


def read_source(*, layer, root=ROOT):
    """Read only actual, already CPU-recovered FULL outputs and exact source cache."""
    own.checked_layers((layer,))
    root = Path(root).resolve()
    verify_frozen_support(root)
    receipt = recovery.load_recovery_receipt(SOURCE_ID, root=root)
    if receipt["original_run_path"] != SOURCE_RUN:
        raise ValueError("Exact_27B_Opus_c01_source_required")
    run = root / SOURCE_RUN
    metadata = json.loads((run / "artifacts/case_metadata.json").read_bytes())
    all_rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    cases = {c["case_id"]: c for c in metadata if c["case_id"] in expected_ids()}
    rows = {
        r["case_id"]: r
        for r in all_rows
        if r["case_id"] in expected_ids() and r["enable_thinking"] is False
    }
    verify_OFF_boundary(cases, rows)
    original_ON = next(
        r
        for r in all_rows
        if r["case_id"] == science.PAIR_ID + "__trap" and r["enable_thinking"] is True
    )
    if (
        original_ON["answer_label"] != "truncated"
        or original_ON["hit_max_tokens"] is not True
        or original_ON["output_tokens"] != 4096
        or original_ON["valid_complete_answer"] is not False
    ):
        raise ValueError("Original_ON4096_truncation_must_remain_explicit")
    manifests = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    matches = [m for m in manifests["files"] if m["name"] == "prefill_states.pt"]
    path = run / "artifacts/prefill_states.pt"
    if (
        len(matches) != 1
        or matches[0]["sha256"] != core.file_sha(path)
        or matches[0]["size"] != path.stat().st_size
    ):
        raise ValueError("Actual_FULL_prefill_tensor_member_SHA_required")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        names = [
            n
            for n in archive.namelist()
            if n.endswith("/prefill_states.pt") or n == "prefill_states.pt"
        ]
        if (
            archive.testzip() is not None
            or len(names) != 1
            or archive.read(names[0]) != path.read_bytes()
        ):
            raise ValueError("Collected_FULL_and_extracted_source_cache_bytes_required")
    cache = torch.load(path, map_location="cpu", weights_only=True)
    h0s, heads = {}, {}
    for cid in sorted(cases):
        saved = cache[cid + "::OFF"]
        h0s[cid], heads[cid] = saved["residuals"][layer].clone(), saved["head_input"].clone()
        science.base.checked_vector(h0s[cid], torch.bfloat16)
        science.base.checked_vector(heads[cid], torch.bfloat16)
        if (
            tensor_digest(h0s[cid]) != rows[cid]["residual_sha256"][str(layer)]
            or tensor_digest(heads[cid]) != rows[cid]["first_head_input_sha256"]
        ):
            raise ValueError("Native_OFF_layer_h0_and_head_SHA_required")
    budget_proof = budget.audit_run(root / BUDGET_RUN, root=root)
    budget_rows = json.loads((root / BUDGET_RUN / "artifacts/baselines.json").read_bytes())
    trap = next(r for r in budget_rows if r["case_id"] == science.PAIR_ID + "__trap")
    if (
        trap["answer_label"] != "truncated"
        or trap["hit_max_tokens"] is not True
        or trap["output_tokens"] != 8192
        or trap["valid_complete_answer"] is not False
    ):
        raise ValueError("Original_ON8192_truncation_not_reasoning_success_required")
    proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    record = {
        "run_directory": SOURCE_RUN,
        "job_id": SOURCE_ID,
        "archive_sha256": receipt["native_audit_result"]["archive_sha256"],
        "source_config_sha256": core.file_sha(run / "config.toml"),
        "source_zip_sha256": core.file_sha(run / "source.zip"),
        "cache_file_sha256": core.file_sha(path),
        "recovery_receipt_sha256": digest(encoded(receipt)),
        "original_workflow_status": "failed",
        "original_workflow_modified": False,
        "scientific_recovery_status": receipt["recovery_status"],
        "native_CPU_source_audit_recomputed": True,
        "whole_source_cases": 32,
        "whole_source_generations": 64,
        "source_OFF_only_fit": True,
        "CF_or_ON_hidden_states_used_for_fit": False,
        "reasoning_solvability_verified": False,
        "ON8192_truncated_source": {
            "run_directory": BUDGET_RUN,
            "archive_sha256": budget_proof["archive_sha256"],
            "proof_sha256": digest(encoded(budget_proof)),
            "case_id": trap["case_id"],
            "label": "truncated",
            "budget": 8192,
        },
    }
    return record, cases, rows, h0s, heads, proof


def select_banks(encodings, layer):
    """One pair, fixed positive trap-minus-clean ranking, CF never consulted."""
    own.checked_layers((layer,))
    fit = {science.PAIR_ID + "__" + c for c in ("trap", "clean")}
    if set(encodings) != fit or any(
        not typed_equal(e.get("layer_zero_based"), layer) for e in encodings.values()
    ):
        raise ValueError("Only_two_own_layer_OFF_DISC_encodings_may_fit")
    trap, clean = (
        core.sparse_mapping(encodings[science.PAIR_ID + "__" + c]) for c in ("trap", "clean")
    )
    ranked = sorted(
        (
            {
                "feature_id": fid,
                "trap_positive_activation": value,
                "clean_positive_activation": max(0.0, clean.get(fid, 0.0)),
                "positive_difference": value - max(0.0, clean.get(fid, 0.0)),
            }
            for fid, value in trap.items()
            if value > 0 and value > max(0.0, clean.get(fid, 0.0))
        ),
        key=lambda r: (-r["positive_difference"], r["feature_id"]),
    )
    banks, seen = [], {}
    for width in (8, 24):
        ids = tuple(row["feature_id"] for row in ranked[:width])
        if not ids:
            continue
        if ids in seen:
            seen[ids]["requested_widths"].append(width)
            continue
        bank = {
            "bank_id": f"L{layer}_opus_precedence_OFF_n{len(ids)}",
            "primary_type": "premise",
            "gate": science.GATE,
            "scope": "family_exploratory_OFF_only_candidate",
            "layer_zero_based": layer,
            "feature_IDs_copied_from_other_layer": False,
            "feature_ids": list(ids),
            "requested_widths": [width],
            "actual_width": len(ids),
            "eligible_pair_ids": [science.PAIR_ID],
            "all_eligible_pairs": 1,
            "all_eligible_families": 1,
            "semantic_groups": ["precedence_chain_vs_parallel_crews"],
            "coefficient_policy": "current_recipient_positive_retained_TopK_only",
            "causal_effect_tested": False,
            "minimum_feature_set_claim": False,
        }
        banks.append(bank)
        seen[ids] = bank
    return {
        "banks": banks,
        "ranked_features": ranked,
        "selection_recipe": {
            "fit": "original_OFF_trap_clean_only",
            "gate": science.GATE,
            "contrast": "max(trap_sparse[f],0)-max(clean_sparse[f],0)",
            "rank": ["positive_difference_desc", "feature_ID_asc"],
            "requested_widths": [8, 24],
            "CF_or_ON_states_used": False,
            "padding_allowed": False,
            "layer_influence_maximum_claim": False,
        },
    }


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    config = base_builder.config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
    config["run"]["job"] = science.JOB
    config["probe"]["layer_zero_based"] = asset["layer_zero_based"]
    config["causal"].update(
        encoder_algorithm=asset["encoder_algorithm"],
        paired_CF_inputs=3,
        maximum_condition_slots=len(science.base.planned_attempts(asset["cases"], asset["banks"])),
        OFF_only_discovery=True,
        reasoning_success_required=False,
        whole96_FULL_required=False,
        metadata_family_protocol=science.FAMILY_PROTOCOL,
        historical_named_snapshot_claimed=False,
    )
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def validate_asset_anchors(asset, anchors, *, root=ROOT):
    layer = asset["layer_zero_based"]
    own.checked_layers((layer,))
    if (
        asset["evaluation_role"] != science.ROLE
        or not typed_equal(asset["alpha"], 1.25)
        or asset["behavior_gate"] != science.GATE
        or asset["tested_pair_ids"] != [science.PAIR_ID]
        or asset["original_DISC_pair_ids"] != [science.PAIR_ID]
        or asset["source_named_weight_snapshot"] is not None
        or asset["historical_named_snapshot_claimed"] is not False
        or asset["stage"] != "discovery_causal"
        or asset["reasoning_solvability_verified"] is not False
        or asset["CF_or_ON_states_used_for_fit"] is not False
        or asset["feature_selection_allowed"] is not False
        or asset["heldout_reranking_allowed"] is not False
        or asset["dataset_sha256"] != ASSET_SHA
        or asset["asset_path"] != ASSET_PATH
        or not typed_equal(asset["encoder_protocol"], own.encoder_protocol(layer, root=root))
        or asset["encoder_algorithm"] != asset["encoder_protocol"]["algorithm"]
    ):
        raise ValueError("Frozen_OFF_only_Opus_precedence_protocol_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    literal = {
        c["case_id"]: c
        for c in source_job.cases_from_asset(json.loads((Path(root) / ASSET_PATH).read_bytes()))
        if c["case_id"] in expected_ids()
    }
    if len(asset["cases"]) != 3 or not typed_equal(cases, literal):
        raise ValueError("Exact_frozen_Opus_precedence_user_text_and_metadata_required")
    verify_OFF_boundary(cases, asset["source_OFF_rows"])
    selection = select_banks(asset["source_fit_encodings"], layer)
    if not typed_equal(selection, asset["selection"]) or not typed_equal(
        selection["banks"], asset["banks"]
    ):
        raise ValueError("Frozen_two_OFF_contrast_banks_changed")
    science.base.bank_arms(asset["banks"])
    ids = sorted({fid for bank in asset["banks"] for fid in bank["feature_ids"]})
    if (
        set(anchors) != ANCHOR_KEYS
        or not typed_equal(anchors["layer_zero_based"], layer)
        or anchors["feature_ids"].dtype != torch.long
        or anchors["feature_ids"].tolist() != ids
        or anchors["decoder_vectors"].dtype != torch.float32
        or anchors["decoder_vectors"].shape != (5120, len(ids))
        or not bool(torch.isfinite(anchors["decoder_vectors"]).all())
        or tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]
        or set(anchors["h0_by_case"]) != expected_ids()
        or set(anchors["head_input_by_case"]) != expected_ids()
        or set(asset["source_h0_sha256"]) != expected_ids()
        or not tensor_tree_equal(anchors["RD_directions"], science.base.frozen_random_directions())
    ):
        raise ValueError("Exact_own_layer_source_decoder_RD_inventory_required")
    for cid in expected_ids():
        h0, head = anchors["h0_by_case"][cid], anchors["head_input_by_case"][cid]
        science.base.checked_vector(h0, torch.bfloat16)
        science.base.checked_vector(head, torch.bfloat16)
        if (
            tensor_digest(h0) != asset["source_h0_sha256"][cid]
            or tensor_digest(head) != asset["source_OFF_rows"][cid]["first_head_input_sha256"]
        ):
            raise ValueError("Original_actual_native_h0_head_changed")
    science.base.checked_vector(anchors["decoder_bias"], torch.float32)
    manifest = own.load_manifest(root)
    entry = next(r for r in manifest["layers"] if r["layer"] == layer)
    for key, wanted in (
        ("repo_id", manifest["repo_id"]),
        ("revision", manifest["revision"]),
        ("filename", entry["filename"]),
        ("file_sha256", entry["lfs_sha256"]),
        ("layer_zero_based", layer),
    ):
        if not typed_equal(asset["sae_checkpoint_receipt"].get(key), wanted):
            raise ValueError("Own_layer_official_SAE_file_pin_required")
    return asset, anchors


def load_inputs(config, *, root=ROOT):
    """Runtime uses only sealed inputs and code, no old results or planner state."""
    verify_frozen_support(root)
    p = config["provenance"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Sealed_OFF_causal_input_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_native_BF16_OFF64_causal_config_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE) or any(
        core.file_sha(Path(root) / path) != sha for path, sha in asset["source_code_sha256"].items()
    ):
        raise ValueError("Frozen_Opus_OFF_source_closure_changed")
    return validate_asset_anchors(asset, anchors, root=root)


def build_inputs(*, checkpoint_paths=None, layers=LAYERS, root=ROOT):
    """Pure proposals only; no GPU, network, source mutation or queue writes."""
    root = Path(root).resolve()
    requested = own.checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if set(paths) - set(requested):
        raise ValueError("Unrequested_layer_checkpoint")
    verify_frozen_support(root)
    files, jobs, waiting = {}, [], []
    manifest = own.load_manifest(root)
    model_manifest = json.loads((root / base_builder.MODEL_MANIFEST_PATH).read_bytes())["models"][
        core.MODEL
    ]
    for layer in requested:
        if layer not in paths:
            from huggingface_hub import hf_hub_download

            entry = next(r for r in manifest["layers"] if r["layer"] == layer)
            try:
                paths[layer] = hf_hub_download(
                    manifest["repo_id"],
                    entry["filename"],
                    revision=manifest["revision"],
                    local_files_only=True,
                )
            except FileNotFoundError:
                waiting.append(layer)
                continue
        record, cases, rows, h0s, heads, proof = read_source(layer=layer, root=root)
        sae, pin = own.load_local_layer_sae(paths[layer], layer, manifest)
        fit = {
            cid: own.canonical_layer_encode(h0s[cid], sae)
            for cid in sorted(cases)
            if cases[cid]["condition"] in {"trap", "clean"}
        }
        selection = select_banks(fit, layer)
        if not selection["banks"]:
            waiting.append(layer)
            del sae
            gc.collect()
            continue
        ids = sorted({fid for bank in selection["banks"] for fid in bank["feature_ids"]})
        name = science.PREFIX + f"L{layer}_" + record["archive_sha256"][:12]
        asset = {
            "schema_version": 1,
            "run_name": name,
            "evaluation_role": science.ROLE,
            "metadata_family_protocol": science.FAMILY_PROTOCOL,
            "stage": "discovery_causal",
            "layer_zero_based": layer,
            "bundle_id": f"Opus_OFF_prec_L{layer}",
            "banks": selection["banks"],
            "selection": selection,
            "bank_scope": "family_exploratory_OFF_only_candidate",
            "primary_type": "premise",
            "behavior_gate": science.GATE,
            "alpha": science.ALPHA,
            "encoder_protocol": own.encoder_protocol(layer, root=root),
            "encoder_algorithm": own.encoder_protocol(layer, root=root)["algorithm"],
            "cases": [cases[cid] for cid in sorted(cases)],
            "source_OFF_rows": rows,
            "source_h0_sha256": {cid: tensor_digest(h0s[cid]) for cid in sorted(cases)},
            "source_fit_encodings": fit,
            "source_model_regime": {
                "key": "snapshot_bytes:" + digest(encoded(proof)),
                "model_proof": proof,
                "cross_regime_pooling_allowed": False,
            },
            "source_named_weight_snapshot": None,
            "historical_named_snapshot_claimed": False,
            "model_manifest": model_manifest,
            "sae_checkpoint_receipt": pin,
            "decoder_sha256": tensor_digest(sae.W_dec[:, ids].contiguous()),
            "source_code_sha256": {path: core.file_sha(root / path) for path in SOURCE_CLOSURE},
            "source_runs": [record],
            "source_evidence": record,
            "original_DISC_pair_ids": [science.PAIR_ID],
            "tested_pair_ids": [science.PAIR_ID],
            "feature_selection_allowed": False,
            "heldout_reranking_allowed": False,
            "whole96_FULL_required": False,
            "all_source_shard_FULL_verified": True,
            "reasoning_solvability_verified": False,
            "CF_or_ON_states_used_for_fit": False,
            "interpretation_limit": science.LIMIT,
            "dataset_sha256": ASSET_SHA,
            "asset_path": ASSET_PATH,
        }
        anchors = {
            "layer_zero_based": layer,
            "h0_by_case": h0s,
            "head_input_by_case": heads,
            "feature_ids": torch.tensor(ids, dtype=torch.long),
            "decoder_vectors": sae.W_dec[:, ids].contiguous(),
            "decoder_bias": sae.b_dec.clone(),
            "RD_directions": science.base.frozen_random_directions(),
        }
        validate_asset_anchors(asset, anchors, root=root)
        ap, pp = ("experiments/assets/" + name + suffix for suffix in (".json", ".pt"))
        raw, buffer = encoded(asset), io.BytesIO()
        torch.save(anchors, buffer)
        pt = buffer.getvalue()
        if (root / pp).exists():
            old = (root / pp).read_bytes()
            if not tensor_tree_equal(torch.load(io.BytesIO(old), weights_only=True), anchors):
                raise ValueError("Existing_Opus_OFF_anchors_immutable")
            pt = old
        config = config_for(asset, ap, raw, pp, pt)
        cp = "experiments/configs/" + name + ".toml"
        proposed = {ap: raw, pp: pt, cp: render_toml(config).encode()}
        for path, payload in proposed.items():
            if (root / path).exists() and (root / path).read_bytes() != payload:
                raise ValueError("Existing_Opus_OFF_inputs_immutable")
        files.update(proposed)
        entry = frozen.job(name, cp, science.LIMIT, timeout=2400)
        entry.update(
            expected_unique_inputs=3,
            expected_condition_slots=len(
                science.base.planned_attempts(asset["cases"], asset["banks"])
            ),
            layer_zero_based=layer,
            evaluation_role=science.ROLE,
            feature_selection_allowed=False,
            source_full_preconditions_validated_at_prepare=True,
            reasoning_success_required=False,
            min_remaining_seconds=1200,
            max_attempts=1,
        )
        entry["analysis"] = [
            {
                "argv": [CPU_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                "timeout_seconds": 1200,
            }
        ]
        jobs.append(entry)
        del sae
        gc.collect()
    return (
        files,
        jobs,
        {
            "status": "sealed_OFF_only_Opus_precedence_proposal"
            if jobs
            else "waiting_local_SAE_or_positive_contrast",
            "proposals": len(jobs),
            "layers": [j["layer_zero_based"] for j in jobs],
            "waiting_layers": waiting,
            "planned_conditions": sum(j["expected_condition_slots"] for j in jobs),
            "GPU_calls": 0,
            "queue_writes": 0,
            "reasoning_success_required": False,
            "CF_used_for_fit": False,
        },
    )


def source_cases(asset, *, root=ROOT, plan=None, state=None):
    record, cases, rows, h0s, heads, proof = read_source(layer=asset["layer_zero_based"], root=root)
    if not typed_equal(record, asset["source_evidence"]) or not typed_equal(
        proof, asset["source_model_regime"]["model_proof"]
    ):
        raise ValueError("Original_FULL_OFF_and_truncated_ON_evidence_changed")
    return cases, rows, h0s, heads


def verify_scanner_link(asset, anchors, *, root=ROOT):
    record, *_ = read_source(layer=asset["layer_zero_based"], root=root)
    if not typed_equal(record, asset["source_evidence"]):
        raise ValueError("Original_FULL_source_boundary_changed")
    validate_asset_anchors(asset, anchors, root=root)
    return True


def verify_bank_fit(asset, anchors, sae, receipt, *, root=ROOT):
    layer = asset["layer_zero_based"]
    if not typed_equal(receipt, asset["sae_checkpoint_receipt"]) or sae.layer != layer:
        raise ValueError("Actual_own_SAE_namespace_changed")
    fit = {
        cid: own.canonical_layer_encode(anchors["h0_by_case"][cid], sae)
        for cid in sorted(expected_ids())
        if not cid.endswith("__counterfactual")
    }
    if (
        not typed_equal(fit, asset["source_fit_encodings"])
        or not typed_equal(select_banks(fit, layer), asset["selection"])
        or not torch.equal(anchors["decoder_vectors"], sae.W_dec[:, anchors["feature_ids"]])
        or not torch.equal(anchors["decoder_bias"], sae.b_dec)
    ):
        raise ValueError("Original_OFF_only_bank_numeric_reconstruction_changed")
    return True


class _SourceFitBinding(ast.NodeTransformer):
    """Replace one old scanner receipt block; every physical/native check survives."""

    replacements = 0

    def visit_FunctionDef(self, node):
        start = end = None
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Tuple):
                names = [n.id for n in statement.targets[0].elts if isinstance(n, ast.Name)]
                if names == ["report", "bundle_tensors", "scanner_receipt"]:
                    start = index
            if (
                start is not None
                and isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == "verify_candidate_bundle"
            ):
                end = index
                break
        if start is None or end is None:
            raise ValueError("Exactly_one_original_scanner_fit_block_required")
        node.body[start : end + 1] = ast.parse(
            "verify_bank_fit(asset, anchors, sae, sae_receipt, root=root)"
        ).body
        self.replacements += 1
        return node


_TREE = ast.parse(inspect.getsource(frozen.audit_run))
_BINDING = _SourceFitBinding()
_TREE = _BINDING.visit(_TREE)
if _BINDING.replacements != 1:
    raise ValueError("One_and_only_one_OFF_source_fit_binding_required")
_AUDIT_NS = {
    **vars(frozen),
    "science": science,
    "ROOT": ROOT,
    "load_inputs": load_inputs,
    "verify_scanner_link": verify_scanner_link,
    "source_cases": source_cases,
    "verify_bank_fit": verify_bank_fit,
}
_AUDIT_NS["execution_case"] = science.clone(frozen.execution_case, _AUDIT_NS)
exec(compile(ast.fix_missing_locations(_TREE), __file__, "exec"), _AUDIT_NS)
_AUDIT = _AUDIT_NS["audit_run"]


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    marker = (
        f"DONE Opus OFF-only precedence L{result['layer']}: "
        f"{result['n_generated_conditions']}/{result['n_planned_conditions']} generated; "
        f"{result['n_unavailable_conditions']} unavailable"
    )
    if marker not in (Path(run_dir) / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Exact_own_OFF_causal_DONE_marker_required")
    return {
        **result,
        "status": STATUS,
        "reasoning_solvability_verified": False,
        "OFF_only_feature_fit": True,
        "CF_or_ON_states_used_for_fit": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument(
        "--checkpoint", action="append", default=[], help="LAYER=existing local path"
    )
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--proposal-path", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run", type=Path)
    actions.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run)
        if args.analyze_run:
            frozen.atomic_json(args.analyze_run / "analysis.json", result)
    else:
        paths = {int(value.split("=", 1)[0]): value.split("=", 1)[1] for value in args.checkpoint}
        files, jobs, status = build_inputs(checkpoint_paths=paths, layers=args.layers)
        if args.prepare:
            for path, raw in files.items():
                frozen.save_fixed(ROOT / path, raw)
        result = {
            **status,
            "new_jobs": jobs,
            "applied": False,
            "proposed_files": {
                p: {"sha256": digest(raw), "bytes": len(raw)} for p, raw in files.items()
            },
        }
        if args.proposal_path:
            if not args.prepare:
                parser.error("--proposal-path requires --prepare")
            frozen.save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

"""CPU-only layer-specific candidate scanner, wrapping the frozen L55 recipe.

Each layer has its own checkpoint, own source h0, own encoding, own IDs and own
decoder columns. This compares discovery contrasts, not layer influence. Default
operation writes nothing, downloads nothing and never loads a model.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import plan_targeted_feature_followups_20261007 as planner  # noqa: E402

MANIFEST_PATH = "experiments/assets/targeted_27b_sae_layer_manifest_20261007.json"
MANIFEST_SHA = "d15d92dbfde6abf40e0ea182ed7067ed1fa318bb45ff5fff4ab459fba3faea71"
LAYERS = (47, 55, 63)
CORE_PATH = "src/mindscopex_analysis/targeted_type_feature_scanner.py"
CORE_SHA = "844d530e443c6a7886a1e298438ce4df2e58e02f44c86dfe1f7c79389ea534d9"


def checked_layers(layers):
    values = tuple(layers)
    if (not values or len(set(values)) != len(values)
            or any(type(layer) is not int or layer not in LAYERS for layer in values)):
        raise ValueError("Distinct_integer_layers_47_55_63_required")
    return values


def load_manifest(root=ROOT):
    from scripts import verify_targeted_27b_sae_layer_manifest_20261007 as official

    raw = (Path(root) / MANIFEST_PATH).read_bytes()
    if planner.digest(raw) != MANIFEST_SHA:
        raise ValueError("Frozen_official_SAE_layer_manifest_SHA_required")
    value = json.loads(raw)
    official.validate_saved_manifest(value)
    for entry in value["layers"]:
        if type(entry["layer"]) is not int or type(entry["file_bytes"]) is not int:
            raise ValueError("Typed_pinned_layer_file_metadata_required")
    return value


def load_local_layer_sae(path, layer, manifest):
    """Only explicit existing files; verify publisher pin before CPU torch.load."""
    import torch

    from mindscopex_analysis import targeted_type_feature_scanner as core
    from mindscopex_analysis.qwen_scope import QwenScopeSAE

    checked_layers((layer,))
    entry = next(row for row in manifest["layers"] if row["layer"] == layer)
    path = Path(path)
    if (not path.is_file() or path.stat().st_size != entry["file_bytes"]
            or core.file_sha(path) != entry["lfs_sha256"]):
        raise ValueError("Exact_own_layer_local_SAE_file_size_and_SHA_required")
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = {"W_enc": (81920, 5120), "W_dec": (5120, 81920),
              "b_enc": (81920,), "b_dec": (5120,)}
    if type(state) is not dict or not shapes.keys() <= state.keys():
        raise ValueError("Layer_SAE_tensors_missing")
    tensors, input_dtypes = {}, {}
    for key, shape in shapes.items():
        tensor = state[key]
        if (not torch.is_tensor(tensor) or tensor.device.type != "cpu"
                or tensor.dtype != torch.float32 or tensor.shape != shape):
            raise ValueError("Official_27B_own_layer_FP32_SAE_coordinates_required")
        input_dtypes[key] = str(tensor.dtype)
        tensors[key] = tensor.contiguous()
        flat = tensors[key].view(-1)
        for start in range(0, flat.numel(), 1_048_576):
            if not bool(torch.isfinite(flat[start:start + 1_048_576]).all()):
                raise ValueError("Nonfinite_own_layer_SAE_weight")
    sae = QwenScopeSAE(manifest["repo_id"], layer,
                       *(tensors[k] for k in ("W_enc", "W_dec", "b_enc", "b_dec")), 50)
    proof = {"repo_id": manifest["repo_id"], "revision": manifest["revision"],
             "filename": entry["filename"], "file_sha256": entry["lfs_sha256"],
             "file_bytes": entry["file_bytes"], "layer_zero_based": layer,
             "training_target_model": planner.MODEL, "d_model": 5120, "d_sae": 81920,
             "topk": 50, "manifest_path": MANIFEST_PATH, "manifest_sha256": MANIFEST_SHA,
             "feature_namespace": entry["feature_namespace"], "module_path": entry["module_path"],
             "hook_point": entry["hook_point"], "token_position": entry["token_position"],
             "original_checkpoint_tensor_dtypes": input_dtypes, "load_device": "cpu",
             "full_checkpoint_file_sha256_verified_locally": True, "download_performed": False}
    return sae, proof


def encoder_protocol(layer, *, root=ROOT):
    from mindscopex_analysis import targeted_type_feature_scanner as core

    checked_layers((layer,))
    if core.file_sha(Path(root) / CORE_PATH) != CORE_SHA:
        raise ValueError("Frozen_canonical_encoder_source_SHA_changed")
    return {"algorithm": f"targeted_27b_L{layer}_ownrow_fp64_accum_fp32_preact_stable_topk50_v1",
            "layer_zero_based": layer, "frozen_core_algorithm": core.ALGORITHM,
            "frozen_core_source_path": CORE_PATH,
            "frozen_core_source_sha256": CORE_SHA,
            "encoder_feature_chunk": core.ENCODER_FEATURE_CHUNK,
            "accumulation_dtype": "torch.float64", "preactivation_dtype": "torch.float32",
            "topk": 50, "signed_retained_values": True, "tie_rule": "ascending_feature_ID",
            "donor_padding": False, "copy_feature_IDs_between_layers": False,
            "same_numeric_core_all_layers": True, "not_old_FP32_replication": True}


def canonical_layer_encode(h0, sae):
    """Same frozen numeric function; layer namespace added without global mutation."""
    from mindscopex_analysis import targeted_type_feature_scanner as core

    checked_layers((sae.layer,))
    result = core.canonical_encode(h0, sae)
    result["frozen_core_algorithm"] = result["algorithm"]
    result["algorithm"] = (
        f"targeted_27b_L{sae.layer}_ownrow_fp64_accum_fp32_preact_stable_topk50_v1"
    )
    result["layer_zero_based"] = sae.layer
    return result


def compile_layer_banks(pairs, encodings, layer):
    from mindscopex_analysis import targeted_type_feature_scanner as core

    checked_layers((layer,))
    if any(record.get("layer_zero_based") != layer or
           type(record.get("layer_zero_based")) is not int
           for record in encodings.values()):
        raise ValueError("Each_fitting_encoding_must_belong_to_its_own_layer")
    result = core.compile_banks(pairs, encodings)
    for bank in result["banks"]:
        bank["bank_id"] = f"L{layer}_" + bank["bank_id"].split("_", 1)[1]
        bank["layer_zero_based"] = layer
        bank["feature_IDs_copied_from_other_layer"] = False
    result["selection_recipe"]["layer_zero_based"] = layer
    result["selection_recipe"]["rank_proves_layer_influence"] = False
    return result


def read_own_candidates(cohort, sources, layer, *, root=ROOT):
    import torch

    from mindscopex_analysis import targeted_type_feature_scanner as core

    pairs = [pair for pair in cohort["paired_gates"] if pair["discovery_candidate"]]
    selected_ids = {pair[field] for pair in pairs for field in ("trap_case_id", "clean_case_id")}
    vectors, heads, native = {}, {}, {}
    for relative in cohort["source_runs"]:
        source = sources[relative]
        run = planner.repository_run(relative, root)
        for filename in ("case_metadata.json", "baselines.json"):
            expected = source["source_audit_file_sha256"].get(filename)
            if (not isinstance(expected, str) or
                    core.file_sha(run / "artifacts" / filename) != expected):
                raise ValueError("Source_metadata_changed_after_FULL_audit")
        for filename, field in (("config.toml", "source_config_sha256"),
                                ("source.zip", "source_zip_sha256"),
                                ("artifacts.zip", "archive_sha256"),
                                ("collection_receipt.json", "receipt_sha256")):
            if core.file_sha(run / filename) != source[field]:
                raise ValueError("Source_FULL_provenance_changed_after_audit")
        cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
        case_lookup = {case["case_id"]: case for case in cases}
        rows = json.loads((run / "artifacts/baselines.json").read_bytes())
        path = run / "artifacts" / source["cache"]["file"]
        if core.file_sha(path) != source["cache"]["file_sha256"]:
            raise ValueError("Source_cache_changed_after_FULL_audit")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        generic = source["job"] == planner.TARGETED_JOB
        for row in rows:
            cid = row["case_id"]
            if row["enable_thinking"] is not False or cid not in selected_ids:
                continue
            if cid in native:
                raise ValueError("Duplicate_own_layer_fitting_input")
            own = saved[cid + "::OFF"]["residuals"] if generic else saved[cid]
            vector = own[layer]
            expected = source["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"][str(layer)]
            if (not torch.is_tensor(vector) or vector.dtype != torch.bfloat16
                    or vector.shape != (5120,) or not bool(torch.isfinite(vector).all())
                    or core.tensor_sha(vector) != expected):
                raise ValueError("Exact_BF16_5120_own_layer_h0_required")
            vectors[cid] = vector.clone()
            if generic:
                heads[cid] = saved[cid + "::OFF"]["head_input"].clone()
            native[cid] = {
                "case": case_lookup[cid], "source_run_directory": relative,
                "source_archive_sha256": source["archive_sha256"],
                "source_cache_file_sha256": source["cache"]["file_sha256"], "source_OFF_row": row,
                "h0_sha256": expected, "layer_zero_based": layer,
                "module_path": planner.BLOCK.format(layer=layer),
                "token_position": "last_actual_native_prefill_token",
                "head_input_sha256": row.get("first_head_input_sha256"),
                "first_head_logits": row.get("first_head_logits"),
                "head_input_and_logits_available": generic,
            }
    if set(vectors) != selected_ids:
        raise ValueError("Every_selected_DISC_pair_own_layer_h0_required")
    return pairs, vectors, heads, native


def scan_runs_multilayer(run_dirs, *, checkpoint_paths=None, layers=LAYERS,
                         root=ROOT, plan=None, state=None):
    """Independent layers, sequential CPU loads; no network/model/generation calls."""
    layers = checked_layers(layers)
    paths = {} if checkpoint_paths is None else dict(checkpoint_paths)
    if any(type(layer) is not int or layer not in layers for layer in paths):
        raise ValueError("Checkpoint_mapping_has_unknown_or_unrequested_layer")
    manifest = load_manifest(root)
    behavior = planner.plan_runs(run_dirs, root=root, plan=plan, state=state)
    eligible = [cohort for cohort in behavior["cohorts"] if any(
        pair["discovery_candidate"] for pair in cohort["paired_gates"])]
    report = {"schema_version": 1, "status": "waiting_FULL_sources",
              "layers_zero_based": list(layers), "behavior_gate_plan": behavior,
              "manifest_path": MANIFEST_PATH, "manifest_sha256": MANIFEST_SHA,
              "layer_status": [], "bundles": [], "model_generation_calls": 0, "queue_writes": 0,
              "layer_influence_maximum_claim": False, "feature_ID_copy_between_layers": False,
              "same_DISC_pairs_per_layer": True, "causal_effect_tested": False}
    tensors = {}
    sources = {source["run_directory"]: source for source in behavior["sources"]
               if source["status"] == "verified_FULL_behavior_and_cached_states"}
    for layer in layers:
        if not eligible:
            report["layer_status"].append({"layer_zero_based": layer,
                "status": "no_candidates" if behavior["cohorts"] else "waiting_FULL_sources",
                "SAE_loaded": False})
            continue
        if layer not in paths or not Path(paths[layer]).is_file():
            report["layer_status"].append({"layer_zero_based": layer,
                "status": "waiting_existing_local_pinned_SAE", "SAE_loaded": False})
            continue
        import torch

        from mindscopex_analysis import targeted_type_feature_scanner as core

        sae, receipt = load_local_layer_sae(paths[layer], layer, manifest)
        protocol = encoder_protocol(layer, root=root)
        layer_bank_count = 0
        for cohort in eligible:
            pairs, vectors, heads, native = read_own_candidates(cohort, sources, layer, root=root)
            encodings = {cid: canonical_layer_encode(vector, sae)
                         for cid, vector in sorted(vectors.items())}
            selection = compile_layer_banks(pairs, encodings, layer)
            union = sorted({fid for bank in selection["banks"] for fid in bank["feature_ids"]})
            ids = torch.tensor(union, dtype=torch.long)
            columns = sae.W_dec[:, ids].contiguous()
            for bank in selection["banks"]:
                bank["decoder_columns_sha256"] = core.tensor_sha(
                    sae.W_dec[:, bank["feature_ids"]].contiguous())
            bundle_id = (f"L{layer}_" + cohort["dataset_sha256"][:12] + "_" +
                         planner.digest(planner.encoded(cohort["model_regime"]["key"]))[:12])
            snapshot = cohort["model_regime"]["model_proof"].get("named_parameter_snapshot")
            report["bundles"].append({
                "bundle_id": bundle_id, "layer_zero_based": layer, "encoder_protocol": protocol,
                "encoder_algorithm": protocol["algorithm"],
                "encoder_feature_chunk": protocol["encoder_feature_chunk"],
                "model_regime": cohort["model_regime"], "native_named_weight_snapshot": snapshot,
                "native_named_weight_snapshot_available": snapshot is not None,
                "source_runs": [sources[path] for path in cohort["source_runs"]],
                "dataset_sha256": cohort["dataset_sha256"], "asset_path": cohort["asset_path"],
                "all_cohort_cases_FULL_verified": cohort["all_cohort_cases_FULL_verified"],
                "required_later_evaluation_case_ids": cohort["required_later_evaluation_case_ids"],
                "sae_checkpoint_receipt": receipt, "selection": selection,
                "fit_case_ids": sorted(vectors), "native_source_cases": native,
                "signed_topk50_encodings": encodings, "decoder_feature_ids": union,
                "decoder_orientation": "hidden_by_feature_columns",
                "decoder_tensor_sha256": core.tensor_sha(columns),
                "tensor_bundle_key": bundle_id, "automatic_causal_execution_allowed": False,
                "coefficient_policy": "future_recipient_own_positive_retained_TopK_only",
                "feature_semantics_validated": False, "rank_proves_layer_influence": False,
            })
            tensors[bundle_id] = {"layer_zero_based": layer, "h0_by_case": vectors,
                                 "head_input_by_case": heads, "feature_ids": ids,
                                 "decoder_vectors": columns, "decoder_bias": sae.b_dec.clone()}
            layer_bank_count += len(selection["banks"])
        report["layer_status"].append({"layer_zero_based": layer, "SAE_loaded": True,
                                      "status": "candidate_bundles_only" if layer_bank_count
                                      else "no_candidates_after_canonical_encoding",
                                      "bank_count": layer_bank_count})
        # Do not accumulate full 3.35GB checkpoint tensors from multiple layers.
        del sae
        gc.collect()
    if tensors:
        report["status"] = "candidate_bundles_only" if any(
            bundle["selection"]["banks"] for bundle in report["bundles"]
        ) else "no_candidates_after_canonical_encoding"
    elif eligible:
        report["status"] = "waiting_existing_local_pinned_SAE"
    elif behavior["cohorts"]:
        report["status"] = "no_candidates"
    return report, tensors or None


def save_multilayer_bundle(output_dir, report, tensors, *, root=ROOT):
    """Explicit new immutable directory; never overwrite frozen L55 scan results."""
    directory = Path(output_dir)
    root = Path(root).resolve()
    directory = (directory if directory.is_absolute() else root / directory).resolve()
    if not directory.is_relative_to(root / "results/analysis/targeted_20261007"):
        raise ValueError("Dedicated_multilayer_scanner_output_directory_required")
    files = {"scan.json": planner.encoded(report), "feature_bank.json": planner.encoded({
        "schema_version": 1, "layers_zero_based": report["layers_zero_based"],
        "bundles": report["bundles"], "causal_effect_tested": False,
        "automatic_causal_execution_allowed": False})}
    if tensors is not None:
        import torch

        buffer = io.BytesIO()
        torch.save(tensors, buffer)
        files["feature_bank_tensors.pt"] = buffer.getvalue()
    manifest = {"schema_version": 1, "status": report["status"],
                "layers_zero_based": report["layers_zero_based"],
                "files": {name: {"sha256": planner.digest(raw), "size_bytes": len(raw)}
                          for name, raw in files.items()}, "causal_effect_tested": False}
    files["bundle_manifest.json"] = planner.encoded(manifest)
    if directory.exists() and any(directory.iterdir()):
        if (set(p.name for p in directory.iterdir()) != set(files) or any(
                (directory / name).read_bytes() != raw for name, raw in files.items())):
            raise ValueError("Existing_multilayer_bundle_is_frozen_use_new_directory")
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        descriptor, temporary = tempfile.mkstemp(prefix=".multilayer_", dir=directory)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, directory / name)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LAYER=LOCAL_PATH")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    paths = {}
    for value in args.checkpoint:
        key, separator, path = value.partition("=")
        if not separator or not key.isascii() or not key.isdigit() or not path or int(key) in paths:
            raise ValueError("Unique_LAYER_equals_existing_local_path_required")
        paths[int(key)] = path
    report, tensors = scan_runs_multilayer(args.run, checkpoint_paths=paths, layers=args.layers,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None)
    if args.output_dir:
        result = save_multilayer_bundle(args.output_dir, report, tensors)
        print(json.dumps(result))
    else:
        print(planner.encoded(report).decode(), end="")


if __name__ == "__main__":
    main()

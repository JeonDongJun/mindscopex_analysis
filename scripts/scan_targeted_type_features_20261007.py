"""Pure local L55 scanner: mandatory FULL behavior audit, no download/GPU/queue.

No checkpoint argument means a plan/waiting report, not implicit SAE loading.
Output files require an explicit dedicated new local directory.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import plan_targeted_feature_followups_20261007 as planner  # noqa: E402


def scan_runs(run_dirs, *, sae_path=None, root=ROOT, plan=None, state=None):
    """Return report/tensor proposal; only caller's explicit output writes anything."""
    report = planner.plan_runs(run_dirs, root=root, plan=plan, state=state)
    cohorts = report["cohorts"]
    qualified = [cohort for cohort in cohorts if any(
        pair["discovery_candidate"] for pair in cohort["paired_gates"]
    )]
    result = {"schema_version": 1, "status": "no_candidates" if cohorts else "waiting_FULL_sources",
              "behavior_gate_plan": report, "layer_zero_based": 55,
              "layers_47_63": "not_encoded_waiting_separate_preregistered_extension",
              "new_algorithm_not_historical_FP32_replication": True,
              "layer_influence_maximum_claim": False, "causal_effect_tested": False,
              "SAE_loaded": False, "model_generation_calls": 0, "queue_writes": 0,
              "bundles": []}
    if not qualified:
        return result, None
    if sae_path is None:
        result["status"] = "waiting_existing_local_pinned_L55_SAE"
        return result, None
    import torch

    from mindscopex_analysis import targeted_type_feature_scanner as scanner

    sae, receipt = scanner.load_local_pinned_sae(sae_path)
    result["SAE_loaded"] = True
    result["sae_checkpoint_receipt"] = receipt
    tensor_bundles = {}
    records = {source["run_directory"]: source for source in report["sources"]
               if source["status"] == "verified_FULL_behavior_and_cached_states"}
    for cohort in qualified:
        pairs = [p for p in cohort["paired_gates"] if p["discovery_candidate"]]
        selected_ids = {p[field] for p in pairs for field in ("trap_case_id", "clean_case_id")}
        native, encodings, h0_by_case, heads = {}, {}, {}, {}
        for relative in cohort["source_runs"]:
            source = records[relative]
            run = planner.repository_run(relative, root)
            for filename in ("case_metadata.json", "baselines.json"):
                expected_json_sha = source["source_audit_file_sha256"].get(filename)
                if (type(expected_json_sha) is not str or
                        planner.digest((run / "artifacts" / filename).read_bytes())
                        != expected_json_sha):
                    raise ValueError("Source_metadata_changed_after_FULL_audit")
            for filename, field in (("config.toml", "source_config_sha256"),
                                    ("source.zip", "source_zip_sha256"),
                                    ("artifacts.zip", "archive_sha256"),
                                    ("collection_receipt.json", "receipt_sha256")):
                if scanner.file_sha(run / filename) != source[field]:
                    raise ValueError("Source_FULL_provenance_changed_after_audit")
            cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
            lookup = {c["case_id"]: c for c in cases}
            rows = json.loads((run / "artifacts/baselines.json").read_bytes())
            path = run / "artifacts" / source["cache"]["file"]
            if planner.digest(path.read_bytes()) != source["cache"]["file_sha256"]:
                raise ValueError("Source_cache_changed_after_FULL_audit")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            generic = source["job"] == planner.TARGETED_JOB
            for row in rows:
                cid = row["case_id"]
                if row["enable_thinking"] is not False or cid not in selected_ids:
                    continue
                if cid in native:
                    raise ValueError("Duplicate_fitting_input")
                vector = saved[cid + "::OFF"]["residuals"][55] if generic else saved[cid][55]
                expected = source["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"]["55"]
                if scanner.tensor_sha(vector) != expected:
                    raise ValueError("Exact_own_h0_changed_after_FULL_audit")
                h0_by_case[cid] = vector.clone()
                encodings[cid] = scanner.canonical_encode(vector, sae)
                head = saved[cid + "::OFF"]["head_input"] if generic else None
                if head is not None:
                    heads[cid] = head.clone()
                native[cid] = {
                    "case": lookup[cid], "source_run_directory": relative,
                    "source_archive_sha256": source["archive_sha256"],
                    "source_cache_file_sha256": source["cache"]["file_sha256"],
                    "source_OFF_row": row,
                    "h0_sha256": expected,
                    "head_input_sha256": row.get("first_head_input_sha256"),
                    "first_head_logits": row.get("first_head_logits"),
                    "head_input_and_logits_available": generic,
                }
        if set(encodings) != selected_ids:
            raise ValueError("Every_selected_DISC_pair_actual_own_h0_required")
        banks = scanner.compile_banks(pairs, encodings)
        union = sorted({fid for bank in banks["banks"] for fid in bank["feature_ids"]})
        feature_ids = torch.tensor(union, dtype=torch.long)
        columns = sae.W_dec[:, feature_ids].contiguous()
        for bank in banks["banks"]:
            bank["decoder_columns_sha256"] = scanner.tensor_sha(
                sae.W_dec[:, bank["feature_ids"]].contiguous()
            )
        bundle_id = "L55_" + cohort["dataset_sha256"][:12] + "_" + \
            planner.digest(planner.encoded(cohort["model_regime"]["key"]))[:12]
        snapshot = cohort["model_regime"]["model_proof"].get("named_parameter_snapshot")
        value = {
            "bundle_id": bundle_id, "model_regime": cohort["model_regime"],
            "native_named_weight_snapshot": snapshot,
            "native_named_weight_snapshot_available": snapshot is not None,
            "source_runs": [records[path] for path in cohort["source_runs"]],
            "dataset_sha256": cohort["dataset_sha256"], "asset_path": cohort["asset_path"],
            "all_cohort_cases_FULL_verified": cohort["all_cohort_cases_FULL_verified"],
            "required_later_evaluation_case_ids": cohort["required_later_evaluation_case_ids"],
            "sae_checkpoint_receipt": receipt, "encoder_algorithm": scanner.ALGORITHM,
            "encoder_feature_chunk": scanner.ENCODER_FEATURE_CHUNK,
            "selection": banks, "fit_case_ids": sorted(selected_ids), "native_source_cases": native,
            "signed_topk50_encodings": encodings,
            "decoder_feature_ids": union, "decoder_orientation": "hidden_by_feature_columns",
            "decoder_tensor_sha256": scanner.tensor_sha(columns),
            "decoder_norms_for_selected_features_descriptive_only": {
                str(fid): float(torch.linalg.vector_norm(sae.W_dec[:, fid].double()))
                for fid in union
            },
            "tensor_bundle_key": bundle_id,
            "automatic_causal_execution_allowed": False,
            "future_recipient_policy": (
                "Encode each recipient's own h0; never reuse a donor coefficient"
            ),
            "missing_old_source_head_metadata_not_fabricated": True,
            "feature_semantics_validated": False, "shared_intuition_feature_claim": False,
        }
        result["bundles"].append(value)
        tensor_bundles[bundle_id] = {"h0_by_case": h0_by_case, "head_input_by_case": heads,
                                    "feature_ids": feature_ids, "decoder_vectors": columns,
                                    "decoder_bias": sae.b_dec.clone()}
    result["status"] = "candidate_bundles_only" if any(
        bundle["selection"]["banks"] for bundle in result["bundles"]
    ) else "no_candidates_after_canonical_encoding"
    return result, tensor_bundles


def save_bundle(output_dir, report, tensors, *, root=ROOT):
    """Explicit immutable local outputs; atomic files, manifest committed last."""
    root = Path(root).resolve()
    directory = Path(output_dir)
    directory = (directory if directory.is_absolute() else root / directory).resolve()
    if not directory.is_relative_to(root / "results/analysis/targeted_20261007"):
        raise ValueError("Dedicated_scanner_output_directory_required")
    import torch

    files = {"scan.json": planner.encoded(report), "feature_bank.json": planner.encoded({
        "schema_version": 1, "layer_zero_based": 55, "bundles": report["bundles"],
        "causal_effect_tested": False, "automatic_causal_execution_allowed": False,
    })}
    if tensors is not None:
        buffer = io.BytesIO()
        torch.save(tensors, buffer)
        files["feature_bank_tensors.pt"] = buffer.getvalue()
    manifest = {"schema_version": 1, "files": {
        name: {"size_bytes": len(raw), "sha256": planner.digest(raw)}
        for name, raw in files.items()}, "status": report["status"],
        "new_algorithm_not_old_numeric_replication": True, "causal_effect_tested": False}
    files["bundle_manifest.json"] = planner.encoded(manifest)
    if directory.exists() and any(directory.iterdir()):
        if not all((directory / name).is_file() and (directory / name).read_bytes() == raw
                   for name, raw in files.items()) or (
                       set(p.name for p in directory.iterdir()) != set(files)):
            raise ValueError("Existing_scanner_bundle_is_frozen_use_new_directory")
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        descriptor, temporary = tempfile.mkstemp(prefix=".scanner_", dir=directory)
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
    parser.add_argument("--checkpoint", type=Path,
                        help="Existing exact official L55 file; no downloads")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Explicit new local CPU bundle directory")
    args = parser.parse_args()
    report, tensors = scan_runs(
        args.run, sae_path=args.checkpoint,
        plan=json.loads(args.queue.read_bytes()) if args.queue else None,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    if args.output_dir:
        manifest = save_bundle(args.output_dir, report, tensors)
        print(json.dumps({"status": report["status"], "manifest": manifest,
                          "banks": sum(len(b["selection"]["banks"]) for b in report["bundles"])}))
    else:
        print(planner.encoded(report).decode(), end="")


if __name__ == "__main__":
    main()

"""Pure bounded local-Jacobian proposal builder and strict FULL CPU auditor.

Does not launch GPUs, write queues or download a model/SAE. Frozen scanner banks
and all historical source cases are re-FULL-verified. No fitted J-Lens is used.
"""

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

from experiments.jobs import targeted_sae_local_jacobian as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import native_local_jacobian as local  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as scanner  # noqa: E402
from scripts import plan_targeted_feature_followups_20261007 as planner  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as source  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import remote_config, render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_sae_local_jacobian.py"
SCRIPT_PATH = "scripts/prepare_targeted_sae_local_jacobian_20261007.py"
KERNEL_PATH = "src/mindscopex_analysis/native_local_jacobian.py"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, KERNEL_PATH, *source.SOURCE_CLOSURE)))
REQUIRED = (
    "config_snapshot.json",
    "original_cohort.json",
    "provenance_validation.json",
    "diagnostics.json",
    "baselines.json",
    "runtime.json",
    "summary.json",
    "progress.json",
    "model_proof.json",
    "source_anchors.pt",
    "probe_tensors.pt",
    "artifact_manifest.json",
    "job.log",
)


def encoded(value):
    return planner.encoded(value)


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    return {
        "run": {"name": asset["run_name"], "job": science.JOB},
        "model": {
            "id": scanner.MODEL,
            "revision": asset["model_manifest"]["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "enable_thinking": False,
            "max_new_tokens": 64,
            "max_retries": 0,
            "use_cache": True,
            "system_prompt": science.native.SYSTEM,
        },
        "probe": {
            "cohort_path": asset_path,
            "anchor_path": anchor_path,
            "layer_zero_based": science.LAYER,
            "n_cases": len(asset["cases"]),
            "endpoint": "observed_OFF_wrong_minus_gold_first_token_raw_logit_gap",
            "finite_steps": list(science.STEPS),
            "max_unique_inputs": science.MAX_CASES,
        },
        "provenance": {
            "cohort_path": asset_path,
            "cohort_sha256": planner.digest(raw_asset),
            "anchor_path": anchor_path,
            "anchor_sha256": planner.digest(raw_anchors),
            "job_source_path": JOB_PATH,
            "job_source_sha256": asset["source_code_sha256"][JOB_PATH],
            "builder_source_path": SCRIPT_PATH,
            "builder_source_sha256": asset["source_code_sha256"][SCRIPT_PATH],
            "kernel_source_path": KERNEL_PATH,
            "kernel_source_sha256": asset["source_code_sha256"][KERNEL_PATH],
            "feature_selection_allowed": False,
            "trained_JLens_evaluated": False,
            "historical_head_metadata_invented": False,
        },
        **remote_config(),
    }


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    provenance = config["provenance"]
    raw_asset = (root / provenance["cohort_path"]).read_bytes()
    raw_anchors = (root / provenance["anchor_path"]).read_bytes()
    if (
        planner.digest(raw_asset) != provenance["cohort_sha256"]
        or planner.digest(raw_anchors) != provenance["anchor_sha256"]
    ):
        raise ValueError("Frozen_local_diagnostic_asset_changed")
    asset = json.loads(raw_asset)
    anchors = torch.load(io.BytesIO(raw_anchors), map_location="cpu", weights_only=True)
    expected = config_for(
        asset, provenance["cohort_path"], raw_asset, provenance["anchor_path"], raw_anchors
    )
    if not typed_equal(config, expected):
        raise ValueError("Prespecified_exact_native_Jacobian_recipe_changed")
    for path, sha in asset["source_code_sha256"].items():
        if scanner.file_sha(root / path) != sha:
            raise ValueError("Frozen_local_diagnostic_source_code_changed")
    cases = asset["cases"]
    if len(cases) != 2 or {c["condition"] for c in cases} != {"trap", "clean"}:
        raise ValueError("Exactly_one_prespecified_DISC_trap_clean_pair_required")
    if len({c["pair_id"] for c in cases}) != 1 or any(c["split"] != "discovery" for c in cases):
        raise ValueError("Same_pair_DISC_only_local_diagnostic_required")
    if any(c["correct_answer"] != cases[0]["correct_answer"] for c in cases):
        raise ValueError("Same_answer_pair_required")
    if set(anchors) != {"h0_by_case", "head_input_by_case", "feature_ids", "decoder_vectors"}:
        raise ValueError("Exact_local_diagnostic_anchor_inventory_required")
    ids = sorted({fid for bank in asset["banks"] for fid in bank["feature_ids"]})
    if anchors["feature_ids"].tolist() != ids or anchors["decoder_vectors"].shape != (
        5120,
        len(ids),
    ):
        raise ValueError("Frozen_L55_decoder_coordinates_changed")
    if tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]:
        raise ValueError("Frozen_L55_decoder_SHA_changed")
    if set(anchors["h0_by_case"]) != {c["case_id"] for c in cases}:
        raise ValueError("Both_source_h0_vectors_required")
    for cid, h0 in anchors["h0_by_case"].items():
        science.causal.checked_vector(h0, torch.bfloat16)
        if tensor_digest(h0) != asset["source_h0_sha256"][cid]:
            raise ValueError("Frozen_own_source_h0_SHA_changed")
    science.causal.bank_arms(asset["banks"])
    return asset, anchors


def build_inputs(bundle_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    report, tensor_bundles, receipt = source.read_scanner_bundle(bundle_dir, root=root)
    if report is None or tensor_bundles is None:
        return {}, [], {"status": "waiting_FULL_scanner", "GPU_calls": 0, "queue_writes": 0}
    code_sha = {path: scanner.file_sha(root / path) for path in SOURCE_CLOSURE}
    manifest = json.loads((root / source.MODEL_MANIFEST_PATH).read_bytes())["models"][scanner.MODEL]
    files, jobs = {}, []
    for bundle in report["bundles"]:
        if not bundle["selection"]["banks"] or bundle.get("native_named_weight_snapshot") is None:
            continue
        cases, rows, h0s, heads = source.source_cases(bundle, root=root, plan=plan, state=state)
        old = tensor_bundles[bundle["tensor_bundle_key"]]
        for (_, gate, scope), banks in sorted(source.candidate_groups(bundle).items()):
            pair_ids = sorted({pid for bank in banks for pid in bank["eligible_pair_ids"]})
            # Prespecified lexicographic first fitted DISC pair, never gradient ranked.
            if not pair_ids:
                continue
            own = sorted(
                (
                    c
                    for c in cases.values()
                    if c["pair_id"] == pair_ids[0] and c["condition"] in {"trap", "clean"}
                ),
                key=lambda c: c["condition"] != "trap",
            )
            if len(own) != 2 or any(c["split"] != "discovery" for c in own):
                raise ValueError("First_frozen_DISC_pair_must_be_FULL")
            trap = next(c for c in own if c["condition"] == "trap")
            clean = next(c for c in own if c["condition"] == "clean")
            wrong_row = rows[trap["case_id"]]
            if (
                wrong_row["answer_label"] not in {"lure", "other"}
                or rows[clean["case_id"]]["answer_label"] != "correct"
            ):
                raise ValueError("Measured_trap_wrong_clean_correct_REQUIRED")
            ids = sorted({fid for bank in banks for fid in bank["feature_ids"]})
            old_ids = old["feature_ids"].tolist()
            columns = old["decoder_vectors"][:, [old_ids.index(fid) for fid in ids]].contiguous()
            name = (
                science.PREFIX
                + planner.digest(encoded([receipt["manifest_sha256"], gate, scope, pair_ids[0]]))[
                    :12
                ]
            )
            asset = {
                "schema_version": 1,
                "run_name": name,
                "evaluation_role": science.ROLE,
                "cases": own,
                "bundle_id": bundle["bundle_id"],
                "banks": banks,
                "bank_scope": scope,
                "behavior_gate": gate,
                "source_runs": bundle["source_runs"],
                "source_OFF_rows": {c["case_id"]: rows[c["case_id"]] for c in own},
                "source_h0_sha256": {c["case_id"]: tensor_digest(h0s[c["case_id"]]) for c in own},
                "source_fit_encodings": {
                    c["case_id"]: bundle["signed_topk50_encodings"][c["case_id"]] for c in own
                },
                "observed_wrong_answer": wrong_row["answer"],
                "observed_wrong_answer_label": wrong_row["answer_label"],
                "designated_foil_not_substituted": True,
                "source_named_weight_snapshot": bundle["native_named_weight_snapshot"],
                "source_model_regime": bundle["model_regime"],
                "model_manifest": manifest,
                "scanner_provenance": receipt,
                "decoder_sha256": tensor_digest(columns),
                "source_code_sha256": code_sha,
                "trained_JLens_evaluated": False,
                "feature_selection_allowed": False,
                "interpretation_limit": science.LIMIT,
            }
            anchors = {
                "h0_by_case": {c["case_id"]: h0s[c["case_id"]] for c in own},
                "head_input_by_case": {
                    c["case_id"]: heads[c["case_id"]] for c in own if c["case_id"] in heads
                },
                "feature_ids": torch.tensor(ids, dtype=torch.long),
                "decoder_vectors": columns,
            }
            asset_path, anchor_path = (
                "experiments/assets/" + name + ".json",
                "experiments/assets/" + name + ".pt",
            )
            raw_asset = encoded(asset)
            buffer = io.BytesIO()
            torch.save(anchors, buffer)
            raw_anchors = buffer.getvalue()
            if (root / anchor_path).exists():
                prior = (root / anchor_path).read_bytes()
                if not tensor_tree_equal(
                    torch.load(io.BytesIO(prior), map_location="cpu", weights_only=True), anchors
                ):
                    raise ValueError("Existing_local_diagnostic_anchors_frozen")
                raw_anchors = prior
            config = config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors)
            config_path = "experiments/configs/" + name + ".toml"
            files.update(
                {
                    asset_path: raw_asset,
                    anchor_path: raw_anchors,
                    config_path: render_toml(config).encode(),
                }
            )
            entry = job(name, config_path, science.LIMIT, timeout=7200)
            entry.update(
                expected_unique_inputs=2,
                expected_baseline_generations=2,
                expected_max_probe_forward_calls=2 * (2 + len(science.causal.bank_arms(banks)) * 4),
                expected_max_backward_calls=2,
                evaluation_role=science.ROLE,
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
            jobs.append(entry)
    return (
        files,
        jobs,
        {
            "status": "bounded_local_Jacobian_proposals_only",
            "proposals": len(jobs),
            "GPU_calls": 0,
            "queue_writes": 0,
        },
    )


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root)
    run = planner.repository_run(run_dir, root)
    receipt, manifest = verify_full_bundle(run)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if config["run"]["job"] != science.JOB:
        raise ValueError("Actual_local_Jacobian_job_required")
    asset, anchors = load_inputs(config, root=root)
    inventory = {r["path"]: r for r in manifest["files"]}
    if set(REQUIRED) - inventory.keys():
        raise ValueError("Complete_local_Jacobian_artifact_inventory_required")
    for name, entry in inventory.items():
        if scanner.file_sha(run / "artifacts" / name) != entry["sha256"]:
            raise ValueError("Every_local_Jacobian_member_SHA_required")
    values = {
        name: json.loads((run / "artifacts" / name).read_bytes())
        for name in REQUIRED
        if name.endswith(".json")
    }
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if archive.read(path) != (root / path).read_bytes():
                raise ValueError("Actual_submitted_local_Jacobian_source_changed")
    original_cases, original_rows, h0s, _ = source.source_cases(
        asset, root=root, plan=plan, state=state
    )
    if not tensor_tree_equal(
        torch.load(run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True),
        anchors,
    ):
        raise ValueError("Actual_local_Jacobian_source_anchor_copy_changed")
    for case in asset["cases"]:
        cid = case["case_id"]
        if (
            not typed_equal(case, original_cases[cid])
            or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
            or not torch.equal(anchors["h0_by_case"][cid], h0s[cid])
        ):
            raise ValueError("Actual_original_FULL_source_case_changed")
    if not typed_equal(values["original_cohort.json"], asset) or not typed_equal(
        values["config_snapshot.json"], config
    ):
        raise ValueError("Actual_local_Jacobian_recipe_changed")
    runtime = values["runtime.json"]
    source.verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["initial_named_snapshot"], asset["source_named_weight_snapshot"])
        or not typed_equal(runtime["final_named_snapshot"], runtime["initial_named_snapshot"])
        or runtime["restoration"]["passed"] is not True
    ):
        raise ValueError("All_named_weights_exact_restoration_required")
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("head_precision_changed") is not False
        or runtime.get("cache_disabled_fallback") is not False
        or not typed_equal(
            runtime["restoration"].get("snapshot"), runtime["initial_named_snapshot"]
        )
    ):
        raise ValueError("No_head_precision_or_cache_fallback_allowed")
    tensors = torch.load(run / "artifacts/probe_tensors.pt", map_location="cpu", weights_only=True)
    diagnostics = values["diagnostics.json"]
    if [c["case_id"] for c in diagnostics] != [c["case_id"] for c in asset["cases"]]:
        raise ValueError("Both_local_diagnostic_inputs_must_remain_visible")
    baseline_rows = values["baselines.json"]
    if len(baseline_rows) != len(diagnostics):
        raise ValueError("One_actual_native_baseline_per_input_required")
    for case, measured, baseline in zip(asset["cases"], diagnostics, baseline_rows, strict=True):
        cid = case["case_id"]
        if measured.get("baseline_generation_calls") != 1 or baseline.get("generation_calls") != 1:
            raise ValueError("Single_native_baseline_not_reused_required")
        for field in ("prompt_token_ids", "generated_token_ids", "raw_text"):
            if not typed_equal(baseline[field], asset["source_OFF_rows"][cid][field]):
                raise ValueError("Actual_native_source_baseline_changed")
        reference = tensors[cid + ":baseline"]
        if not torch.equal(reference["state"], anchors["h0_by_case"][cid]) or not torch.equal(
            reference["actual"], anchors["h0_by_case"][cid]
        ):
            raise ValueError("Actual_native_baseline_h0_must_equal_original_source")
        if tensor_digest(reference["head_input"]) != baseline["first_head_input_sha256"]:
            raise ValueError("Actual_native_baseline_head_input_SHA_changed")
        if measured["native_forward_kwargs_receipt"].get("use_cache") is not True or measured[
            "native_forward_kwargs_receipt"
        ]["input_ids"]["sha256"] != tensor_digest(
            torch.tensor([baseline["prompt_token_ids"]], dtype=torch.long)
        ):
            raise ValueError("Original_actual_native_forward_kwargs_identity_changed")
        if measured["status"] != "local_diagnostic_available":
            if (
                not measured["status"].startswith("unavailable_")
                or measured.get("gradient_attribution_allowed") not in {None, False}
                or "attribution" in measured
            ):
                raise ValueError("Unavailable_local_gradient_cannot_claim_attribution")
            continue
        endpoint = measured["endpoint"]["endpoints"]
        if (
            endpoint["observed_wrong"]["answer"] != asset["observed_wrong_answer"]
            or endpoint["correct"]["answer"] != case["correct_answer"]
        ):
            raise ValueError("Measured_OTHER_and_gold_endpoints_required")
        wrong, correct = (
            endpoint["observed_wrong"]["first_token_id"],
            endpoint["correct"]["first_token_id"],
        )
        if wrong == correct:
            raise ValueError("First_token_collision_cannot_be_attributed")
        trap = next(c for c in asset["cases"] if c["condition"] == "trap")
        clean = next(c for c in asset["cases"] if c["condition"] == "clean")
        if (
            wrong != asset["source_OFF_rows"][trap["case_id"]]["generated_token_ids"][0]
            or correct != asset["source_OFF_rows"][clean["case_id"]]["generated_token_ids"][0]
        ):
            raise ValueError("Endpoints_must_match_observed_original_native_first_tokens")
        reference, identity, differentiated = (
            tensors[cid + ":" + name] for name in ("baseline", "identity", "gradient")
        )
        local.require_exact_reference(identity, reference)
        local.require_exact_reference(differentiated, reference)
        if not torch.equal(reference["state"], anchors["h0_by_case"][cid]) or reference[
            "score"
        ] != float(reference["logits"][wrong].float() - reference["logits"][correct].float()):
            raise ValueError("Exact_native_reference_gap_and_h0_required")
        if not typed_equal(
            measured["identity"], science.score_receipt(identity)
        ) or not typed_equal(measured["gradient"], science.score_receipt(differentiated)):
            raise ValueError("Actual_native_probe_tensor_receipts_changed")
        expected_attribution = science.gradient_attribution(
            differentiated["gradient"],
            asset["source_fit_encodings"][cid],
            asset["banks"],
            anchors["decoder_vectors"],
            anchors["feature_ids"].tolist(),
            anchors["h0_by_case"][cid],
        )
        if not typed_equal(expected_attribution, measured["attribution"]):
            raise ValueError("Actual_frozen_direction_attribution_recount_failed")
        physical = science.physical_directions(
            anchors["h0_by_case"][cid],
            asset["source_fit_encodings"][cid],
            asset["banks"],
            anchors["decoder_vectors"],
            anchors["feature_ids"].tolist(),
        )
        expected_finite = []
        for arm, direction in physical.items():
            for step in science.STEPS:
                plus, minus = (tensors[cid + f":{arm}_{sign}_{step}"] for sign in ("plus", "minus"))
                for sign, actual in ((1, plus), (-1, minus)):
                    wanted = (
                        anchors["h0_by_case"][cid].float()
                        + sign * step * direction["physical_delta"]
                    ).bfloat16()
                    if (
                        not torch.equal(actual["state"], anchors["h0_by_case"][cid])
                        or not torch.equal(actual["actual"], wanted)
                        or actual["score"]
                        != float(
                            actual["logits"][wrong].float() - actual["logits"][correct].float()
                        )
                    ):
                        raise ValueError("Measured_small_BF16_edit_or_raw_logit_gap_changed")
                expected_finite.append(
                    {
                        "arm": arm,
                        **local.finite_edit_record(
                            differentiated["gradient"],
                            anchors["h0_by_case"][cid],
                            direction["physical_delta"],
                            step,
                            plus,
                            minus,
                            reference["score"],
                        ),
                        "plus": science.score_receipt(plus),
                        "minus": science.score_receipt(minus),
                    }
                )
        if not typed_equal(expected_finite, measured["finite_edits"]):
            raise ValueError("Measured_finite_edits_recount_failed")
        if (
            measured["probe_forward_calls"] != 2 + len(physical) * 4
            or measured["backward_calls"] != 1
        ):
            raise ValueError("Bounded_one_backward_and_forward_only_probe_matrix_required")
    recounted = science.summarize(
        diagnostics,
        complete=values["progress.json"]["stage"] == "complete",
        weights=True,
        restoration=True,
    )
    if not typed_equal(recounted, values["summary.json"]) or not recounted["technical_completed"]:
        raise ValueError("Complete_local_diagnostic_recount_required")
    return {
        **recounted,
        "status": "verified_FULL_bounded_native_local_Jacobian_diagnostic",
        "run_name": config["run"]["name"],
        "archive_sha256": receipt["archive_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.analyze_run:
        result = audit_run(args.analyze_run, plan=plan, state=state)
        atomic_json(Path(args.analyze_run) / "analysis.json", result)
    else:
        files, jobs, status = build_inputs(args.bundle_dir, plan=plan, state=state)
        path = "_workspace/next_experiments_20261007/local_jacobian_proposal.json"
        if args.prepare:
            for name, raw in files.items():
                save_fixed(ROOT / name, raw)
            save_fixed(ROOT / path, encoded({"version": 1, "jobs": jobs, **status}))
        result = {
            **status,
            "prepared": args.prepare,
            "jobs": jobs,
            "proposal_path": path,
            "files": list(files),
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

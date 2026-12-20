"""Explicit new local causal proposals and strict FULL CPU audit; NEVER a queue writer.

Absent scanner banks/FULL recipients yield zero proposals. DISC bank construction
is independently rechecked; heldout/CF never influence feature choice or strength.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs import targeted_type_bank_causal as science  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import numeric_controls  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as scanner  # noqa: E402
from scripts import plan_targeted_feature_followups_20261007 as planner  # noqa: E402
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import remote_config, render_toml  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_type_bank_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_type_bank_causal_20261007.py"
SCANNER_PATH = "src/mindscopex_analysis/targeted_type_feature_scanner.py"
MODEL_MANIFEST_PATH = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
SOURCE_CLOSURE = (
    JOB_PATH,
    SCRIPT_PATH,
    SCANNER_PATH,
    "experiments/jobs/targeted_multimodel_behavior_v2.py",
    "experiments/jobs/greedy_counterfactual_behavior.py",
    "experiments/jobs/greedy_cat_component_precision.py",
    "experiments/jobs/cohort_reasoning_behavior.py",
    "experiments/jobs/sae_precision_bridge.py",
    "src/mindscopex_analysis/generation_patching.py",
    "src/mindscopex_analysis/generation.py",
    "src/mindscopex_analysis/activation_patching.py",
    "src/mindscopex_analysis/qwen_scope.py",
    "src/mindscopex_analysis/models.py",
)
NATIVE_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
AUDIT_QUEUE = "experiments/queues/targeted_validation_20261007.json"
AUDIT_STATE = "/home/jdj98/mindscopex_supervision/targeted_validation_20261007/state.json"
REQUIRED = (
    "config_snapshot.json",
    "original_cohort.json",
    "case_metadata.json",
    "provenance_validation.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "baselines.json",
    "responses.json",
    "runtime.json",
    "sparse_activations.json",
    "control_receipts.json",
    "summary.json",
    "progress.json",
    "model_proof.json",
    "sae_checkpoint_receipt.json",
    "artifact_manifest.json",
)


def encoded(value):
    return planner.encoded(value)


def read_scanner_bundle(directory, *, root=ROOT):
    root = Path(root).resolve()
    path = Path(directory)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root / "results/analysis/targeted_20261007"):
        raise ValueError("Dedicated_FULL_scanner_directory_required")
    if not (path / "bundle_manifest.json").is_file():
        return None, None, {"status": "waiting_scanner_manifest", "proposals": 0}
    manifest_raw = (path / "bundle_manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    allowed = {"scan.json", "feature_bank.json", "feature_bank_tensors.pt"}
    if not isinstance(manifest.get("files"), dict) or set(manifest["files"]) - allowed:
        raise ValueError("Exact_scanner_manifest_inventory_required")
    files = {}
    for name, receipt in manifest["files"].items():
        raw = (path / name).read_bytes()
        if len(raw) != receipt["size_bytes"] or planner.digest(raw) != receipt["sha256"]:
            raise ValueError("Frozen_scanner_member_SHA_changed")
        files[name] = raw
    report = json.loads(files["scan.json"])
    feature_bank = json.loads(files["feature_bank.json"])
    if not typed_equal(feature_bank.get("bundles"), report.get("bundles")):
        raise ValueError("Scanner_feature_bank_and_report_mismatch")
    receipt = {
        "scanner_directory": path.relative_to(root).as_posix(),
        "manifest_sha256": planner.digest(manifest_raw),
        "manifest": manifest,
    }
    if not report.get("bundles") or "feature_bank_tensors.pt" not in files:
        return report, None, {**receipt, "status": "waiting_no_candidate_tensors", "proposals": 0}
    tensors = torch.load(
        io.BytesIO(files["feature_bank_tensors.pt"]), map_location="cpu", weights_only=True
    )
    if set(tensors) != {b["tensor_bundle_key"] for b in report["bundles"]}:
        raise ValueError("Exact_scanner_tensor_bundle_keys_required")
    return report, tensors, receipt


def source_cases(bundle, *, root=ROOT, plan=None, state=None):
    """All existing source case rows/states re-FULL-audited, not cached summaries."""
    cases, rows, h0s, heads = {}, {}, {}, {}
    for expected in bundle["source_runs"]:
        record, contents = planner.collect_source(
            expected["run_directory"], root=root, plan=plan, state=state
        )
        if contents is None or not typed_equal(record, expected):
            raise ValueError("Original_FULL_scanner_source_provenance_changed")
        run = planner.repository_run(expected["run_directory"], root)
        cache = torch.load(
            run / "artifacts" / expected["cache"]["file"], map_location="cpu", weights_only=True
        )
        generic = expected["job"] == planner.TARGETED_JOB
        off = {r["case_id"]: r for r in contents["rows"] if r["enable_thinking"] is False}
        for case in contents["cases"]:
            cid = case["case_id"]
            if cid in cases:
                raise ValueError("No_posthoc_duplicate_source_case_choice")
            vector = cache[cid + "::OFF"]["residuals"][55] if generic else cache[cid][55]
            if (
                tensor_digest(vector)
                != expected["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"]["55"]
            ):
                raise ValueError("FULL_cached_recipient_h0_changed")
            cases[cid], rows[cid], h0s[cid] = case, off[cid], vector.clone().contiguous()
            if generic:
                heads[cid] = cache[cid + "::OFF"]["head_input"].clone().contiguous()
    return cases, rows, h0s, heads


def candidate_groups(bundle):
    groups = defaultdict(list)
    for bank in bundle["selection"]["banks"]:
        if bank.get("scope") not in {"type_common_candidate", "family_exploratory_candidate"}:
            raise ValueError("Declared_lineage_candidate_scope_required")
        groups[bank["primary_type"], bank["gate"], bank["scope"]].append(bank)
    for banks in groups.values():
        science.bank_arms(banks)
    return groups


def pair_units(cases, pair_ids, *, split):
    units = []
    for pid in sorted(pair_ids):
        own = [case for case in cases.values() if case["pair_id"] == pid]
        pair = [c for c in own if c["condition"] in {"trap", "clean"} and c["split"] == split]
        cf = [
            c
            for c in own
            if c["condition"] in {"counterfactual", "counterfactual_1", "counterfactual_2"}
        ]
        if {c["condition"] for c in pair} != {"trap", "clean"} or not cf:
            raise ValueError("Selected_pair_requires_FULL_trap_clean_and_paired_CF")
        order = {
            "trap": 0,
            "clean": 1,
            "counterfactual": 2,
            "counterfactual_1": 2,
            "counterfactual_2": 3,
        }
        unit = sorted(pair + cf, key=lambda c: (order[c["condition"]], c["case_id"]))
        if len(unit) > science.MAX_INPUTS:
            raise ValueError("One_whole_pair_plus_CF_exceeds_prespecified_chunk")
        units.append(unit)
    return units


def chunk_units(units):
    chunks, current = [], []
    for unit in units:
        if not unit or len(unit) > science.MAX_INPUTS:
            raise ValueError("Nonempty_bounded_whole_pair_unit_required")
        if current and len(current) + len(unit) > science.MAX_INPUTS:
            chunks.append(current)
            current = []
        current.extend(unit)
    if current:
        chunks.append(current)
    return chunks


def arithmetic_cases():
    return [
        {
            "case_id": c.case_id,
            "pair_id": c.case_id,
            "template_id": c.case_id,
            "semantic_group": c.case_id,
            "primary_type": "numeric_control",
            "condition": "numeric_control",
            "split": "safety_only",
            "prompt": c.prompt,
            "question": c.prompt,
            "correct_answer": c.correct_answer,
            "lure_answer": c.lure_answer,
            "source_kind": "new_preregistered_arithmetic_control",
            "label_role": "numeric_foil_not_cognitive_lure",
        }
        for c in numeric_controls()
    ]


def verify_source_model(proof, asset):
    manifest = asset["model_manifest"]
    if (
        proof.get("model_id") != scanner.MODEL
        or proof.get("requested_revision") != manifest["revision"]
        or proof.get("config_sha256") != manifest["config_sha256"]
        or not typed_equal(proof.get("verified_snapshot_shards"), manifest["shards"])
        or proof.get("native_consumed_files_attested") is not False
        or proof.get("head_dtype") != "torch.bfloat16"
    ):
        raise ValueError("Current_full_pinned_model_snapshot_proof_required")
    original = asset["source_model_regime"]["model_proof"]
    if asset["source_named_weight_snapshot"] is None:
        for field in (
            "requested_revision",
            "config_sha256",
            "verified_snapshot_shards",
            "head_dtype",
            "model_class",
            "processor_class",
            "tokenizer_class",
            "chat_template_sha256",
        ):
            if not typed_equal(proof.get(field), original.get(field)):
                raise ValueError("Original_native_pinned_model_protocol_continuity_changed")
    # Historical named-weight sources are linked ONLY by exact runtime named hashes.
    # Unknown original HF commit remains unknown: never infer it from current metadata.


def config_for(asset, asset_path, raw_asset, anchor_path, raw_anchors):
    paths = {"job_source": JOB_PATH, "builder_source": SCRIPT_PATH, "scanner_source": SCANNER_PATH}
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
            "layer_zero_based": 55,
            "n_cases": len(asset["cases"]),
            "capture_residual_layers": [],
        },
        "causal": {
            "alpha": science.ALPHA,
            "encoder_algorithm": scanner.ALGORITHM,
            "stage": asset["stage"],
            "max_unique_inputs": science.MAX_INPUTS,
        },
        "provenance": {
            "cohort_path": asset_path,
            "cohort_sha256": planner.digest(raw_asset),
            "anchor_path": anchor_path,
            "anchor_sha256": planner.digest(raw_anchors),
            **{key + "_path": path for key, path in paths.items()},
            **{key + "_sha256": asset["source_code_sha256"][path] for key, path in paths.items()},
            "feature_selection_allowed": False,
            "independent_final_test": False,
        },
        **remote_config(),
    }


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
        raise ValueError("Frozen_causal_asset_or_anchor_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(raw_anchors), map_location="cpu", weights_only=True)
    if not typed_equal(
        config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], raw_anchors)
    ):
        raise ValueError("Prespecified_native_causal_recipe_changed")
    for path, expected in asset["source_code_sha256"].items():
        if scanner.file_sha(root / path) != expected:
            raise ValueError("Frozen_causal_algorithm_source_changed")
    if (
        asset["encoder_algorithm"] != scanner.ALGORITHM
        or asset["alpha"] != science.ALPHA
        or not 0 < len(asset["cases"]) <= science.MAX_INPUTS
        or len({c["case_id"] for c in asset["cases"]}) != len(asset["cases"])
    ):
        raise ValueError("Bounded_frozen_current_recipient_protocol_required")
    if set(anchors) != {
        "h0_by_case",
        "head_input_by_case",
        "feature_ids",
        "decoder_vectors",
        "decoder_bias",
        "RD_directions",
    }:
        raise ValueError("Exact_recipient_source_anchor_inventory_required")
    ids = sorted({fid for bank in asset["banks"] for fid in bank["feature_ids"]})
    if anchors["feature_ids"].tolist() != ids or anchors["decoder_vectors"].shape != (
        5120,
        len(ids),
    ):
        raise ValueError("Frozen_bank_decoder_coordinates_changed")
    if tensor_digest(anchors["decoder_vectors"]) != asset["decoder_sha256"]:
        raise ValueError("Frozen_selected_decoder_SHA_changed")
    if set(anchors["h0_by_case"]) != set(asset["source_OFF_rows"]):
        raise ValueError("Exact_existing_recipient_source_baseline_inventory_required")
    for cid, h0 in anchors["h0_by_case"].items():
        science.checked_vector(h0, torch.bfloat16)
        if tensor_digest(h0) != asset["source_h0_sha256"][cid]:
            raise ValueError("Original_recipient_h0_SHA_changed")
    if set(anchors["RD_directions"]) != set(science.SEEDS):
        raise ValueError("Prespecified_three_random_direction_seeds_required")
    if asset["stage"] == "discovery_causal":
        for case in asset["cases"]:
            if case["condition"] in {"trap", "clean"} and case["split"] != "discovery":
                raise ValueError("Heldout_cannot_enter_discovery_causal_stage")
    elif asset["stage"] != "conditional_whole_family_validation":
        raise ValueError("Known_preregistered_causal_stage_required")
    return asset, anchors


def build_inputs(
    bundle_dir,
    *,
    checkpoint=None,
    stage="discovery_causal",
    validated_runs=(),
    root=ROOT,
    plan=None,
    state=None,
):
    """Pure file bytes and proposals only; no write unless caller explicitly prepares."""
    root = Path(root).resolve()
    report, tensors, receipt = read_scanner_bundle(bundle_dir, root=root)
    if (
        report is None
        or tensors is None
        or not any(b["selection"]["banks"] for b in report["bundles"])
    ):
        return {}, [], {**receipt, "status": "waiting_no_eligible_scanner_bank", "proposals": 0}
    if checkpoint is None:
        return (
            {},
            [],
            {
                **receipt,
                "status": "waiting_existing_pinned_SAE_for_independent_bank_audit",
                "proposals": 0,
            },
        )
    sae, sae_receipt = scanner.load_local_pinned_sae(checkpoint)
    model_manifest = json.loads((root / MODEL_MANIFEST_PATH).read_bytes())["models"][scanner.MODEL]
    source_code = {path: scanner.file_sha(root / path) for path in SOURCE_CLOSURE}
    files, proposals = {}, []
    validated = [
        audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
        for run in validated_runs
    ]
    for bundle in report["bundles"]:
        if not bundle["selection"]["banks"]:
            continue
        cases, rows, h0s, heads = source_cases(bundle, root=root, plan=plan, state=state)
        old = tensors[bundle["tensor_bundle_key"]]
        fit_ids = set(bundle["fit_case_ids"])
        if not fit_ids <= cases.keys() or set(old["h0_by_case"]) != fit_ids:
            raise ValueError("Original_DISC_fit_inventory_changed")
        recalculated = {cid: scanner.canonical_encode(h0s[cid], sae) for cid in sorted(fit_ids)}
        if not typed_equal(recalculated, bundle["signed_topk50_encodings"]):
            raise ValueError("Frozen_DISC_signed_encoding_changed_bit_exact_gate")
        actual_plan = planner.plan_runs(
            [r["run_directory"] for r in bundle["source_runs"]], root=root, plan=plan, state=state
        )
        cohorts = [
            c
            for c in actual_plan["cohorts"]
            if c["dataset_sha256"] == bundle["dataset_sha256"]
            and c["model_regime"]["key"] == bundle["model_regime"]["key"]
        ]
        if len(cohorts) != 1:
            raise ValueError("Unique_original_FULL_model_regime_cohort_required")
        compiled = scanner.compile_banks(cohorts[0]["paired_gates"], recalculated)
        for bank in compiled["banks"]:
            bank["decoder_columns_sha256"] = scanner.tensor_sha(
                sae.W_dec[:, bank["feature_ids"]].contiguous()
            )
        if not typed_equal(compiled, bundle["selection"]):
            raise ValueError("Frozen_DISC_only_bank_selection_changed")
        for (kind, gate, scope), banks in sorted(candidate_groups(bundle).items()):
            original_pair_ids = sorted({pid for bank in banks for pid in bank["eligible_pair_ids"]})
            if stage == "discovery_causal":
                chunks = chunk_units(pair_units(cases, original_pair_ids, split="discovery"))
                conditional = []
            elif stage == "conditional_whole_family_validation":
                candidates = [
                    a
                    for a in validated
                    if a["bundle_id"] == bundle["bundle_id"]
                    and a["primary_type"] == kind
                    and a["behavior_gate"] == gate
                ]
                if not validation_gate(candidates, original_pair_ids):
                    continue
                held_ids = sorted(
                    {
                        c["pair_id"]
                        for c in cases.values()
                        if c["primary_type"] == kind
                        and c["split"] == "internal_heldout_development"
                    }
                )
                chunks = chunk_units(
                    pair_units(cases, held_ids, split="internal_heldout_development")
                )
                chunks.append(arithmetic_cases())
                conditional = [
                    {"run_directory": a["run_directory"], "archive_sha256": a["archive_sha256"]}
                    for a in candidates
                ]
            else:
                raise ValueError("Only_frozen_DISC_or_conditional_validation_stage_supported")
            for index, chunk in enumerate(chunks, 1):
                key = planner.digest(
                    encoded([bundle["bundle_id"], receipt["manifest_sha256"], kind, gate, stage])
                )[:12]
                name = science.PREFIX + key + f"_c{index:02d}"
                asset_path = "experiments/assets/" + name + ".json"
                anchor_path = "experiments/assets/" + name + ".pt"
                ids = sorted({fid for bank in banks for fid in bank["feature_ids"]})
                own_ids = {c["case_id"] for c in chunk}
                asset = {
                    "schema_version": 1,
                    "run_name": name,
                    "evaluation_role": science.ROLE,
                    "stage": stage,
                    "bundle_id": bundle["bundle_id"],
                    "banks": banks,
                    "bank_scope": scope,
                    "primary_type": kind,
                    "behavior_gate": gate,
                    "alpha": science.ALPHA,
                    "encoder_algorithm": scanner.ALGORITHM,
                    "cases": chunk,
                    "source_OFF_rows": {cid: rows[cid] for cid in sorted(own_ids & rows.keys())},
                    "source_h0_sha256": {
                        cid: tensor_digest(h0s[cid]) for cid in sorted(own_ids & h0s.keys())
                    },
                    "source_fit_encodings": {
                        cid: recalculated[cid] for cid in sorted(own_ids & fit_ids)
                    },
                    "source_model_regime": bundle["model_regime"],
                    "source_named_weight_snapshot": bundle["native_named_weight_snapshot"],
                    "model_manifest": model_manifest,
                    "sae_checkpoint_receipt": sae_receipt,
                    "decoder_sha256": tensor_digest(sae.W_dec[:, ids].contiguous()),
                    "source_code_sha256": source_code,
                    "scanner_provenance": receipt,
                    "source_runs": bundle["source_runs"],
                    "conditional_source_runs": conditional,
                    "original_DISC_pair_ids": original_pair_ids,
                    "feature_selection_allowed": False,
                    "heldout_reranking_allowed": False,
                    "one_SAE_site55_not_maximum_layer_influence_proof": True,
                    "followup_controls_not_yet_tested": [
                        "active_random_feature_count_and_norm_matched_RA3",
                        "separate_preregistered_alpha1.0_with_per_alpha_K24_norm_RD3",
                    ],
                    "interpretation_limit": science.LIMIT,
                }
                anchors = {
                    "h0_by_case": {cid: h0s[cid] for cid in sorted(own_ids & h0s.keys())},
                    "head_input_by_case": {
                        cid: heads[cid] for cid in sorted(own_ids & heads.keys())
                    },
                    "feature_ids": torch.tensor(ids, dtype=torch.long),
                    "decoder_vectors": sae.W_dec[:, ids].contiguous(),
                    "decoder_bias": sae.b_dec.clone(),
                    "RD_directions": science.frozen_random_directions(),
                }
                raw = encoded(asset)
                buffer = io.BytesIO()
                torch.save(anchors, buffer)
                anchor_raw = buffer.getvalue()
                if (root / anchor_path).exists():
                    prior = (root / anchor_path).read_bytes()
                    if not tensor_tree_equal(
                        torch.load(io.BytesIO(prior), map_location="cpu", weights_only=True),
                        anchors,
                    ):
                        raise ValueError("Existing_causal_anchors_frozen_use_new_protocol")
                    anchor_raw = prior
                config = config_for(asset, asset_path, raw, anchor_path, anchor_raw)
                config_path = "experiments/configs/" + name + ".toml"
                files.update(
                    {
                        asset_path: raw,
                        anchor_path: anchor_raw,
                        config_path: render_toml(config).encode(),
                    }
                )
                entry = job(name, config_path, science.LIMIT, timeout=7200)
                entry.update(
                    expected_unique_inputs=len(chunk),
                    expected_condition_slots=len(science.planned_attempts(chunk, banks)),
                    evaluation_role=science.ROLE,
                    feature_selection_allowed=False,
                    stage=stage,
                    bank_scope=scope,
                    source_bundle_id=bundle["bundle_id"],
                )
                entry["analysis"] = [
                    {
                        "argv": [
                            NATIVE_PYTHON,
                            SCRIPT_PATH,
                            "--analyze-run",
                            "{run_dir}",
                            "--queue",
                            AUDIT_QUEUE,
                            "--state",
                            AUDIT_STATE,
                        ],
                        "timeout_seconds": 900,
                    }
                ]
                proposals.append(entry)
    return (
        files,
        proposals,
        {
            **receipt,
            "status": "causal_proposals_only" if proposals else "waiting_no_eligible_stage",
            "proposals": len(proposals),
            "GPU_calls": 0,
            "queue_writes": 0,
            "stage": stage,
        },
    )


def validation_gate(audits, required_pair_ids):
    """All DISC recipients + safety controls first; no heldout result selects a bank."""
    if not audits or any(
        a["stage"] != "discovery_causal" or not a["causal_protocol_gate"] for a in audits
    ):
        return False
    if len({a["run_directory"] for a in audits}) != len(audits):
        raise ValueError("Duplicate_validation_run_is_not_independent_evidence")
    case_ids = [cid for a in audits for cid in a["case_ids_tested"]]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Overlapping_DISC_replays_cannot_choose_a_causal_bank")
    all_pairs = {pid for a in audits for pid in a["DISC_pair_ids_tested"]}
    if all_pairs != set(required_pair_ids):
        return False
    strata = [s for a in audits for s in a["strata"] if s["arm"] == "K24"]
    rescued = sum(
        s["foil_to_correct"] + s["OTHER_to_correct"] for s in strata if s["condition"] == "trap"
    )
    harmed = sum(s["correct_to_noncorrect"] for s in strata)
    return (
        rescued > 0
        and harmed == 0
        and all(s["available_cases"] == s["planned_cases"] for s in strata)
    )


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, _, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_causal_remote_job_identity_changed")
    original_cases, original_rows, original_h0s, original_heads = source_cases(
        asset, root=root, plan=plan, state=state
    )
    for case in asset["cases"]:
        cid = case["case_id"]
        if cid in asset["source_OFF_rows"]:
            if (
                not typed_equal(case, original_cases[cid])
                or not typed_equal(asset["source_OFF_rows"][cid], original_rows[cid])
                or not torch.equal(anchors["h0_by_case"][cid], original_h0s[cid])
            ):
                raise ValueError("Original_FULL_recipient_source_changed_after_prepare")
            if cid in anchors["head_input_by_case"] and not torch.equal(
                anchors["head_input_by_case"][cid], original_heads[cid]
            ):
                raise ValueError("Original_FULL_available_head_source_changed")
    saved_anchors = torch.load(
        run / "artifacts/source_anchors.pt", map_location="cpu", weights_only=True
    )
    if not tensor_tree_equal(saved_anchors, anchors):
        raise ValueError("Archived_actual_source_anchor_copy_changed")
    if (
        not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["original_cohort.json"], asset)
        or not typed_equal(values["case_metadata.json"], asset["cases"])
    ):
        raise ValueError("Actual_causal_recipe_or_case_inventory_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path in (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        ):
            if archive.read(path) != (root / path).read_bytes():
                raise ValueError("Exact_submitted_causal_source_DNA_changed")
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    expected_attempts = science.planned_attempts(asset["cases"], asset["banks"])
    if [(a["case_id"], a["arm"]) for a in attempts] != [
        (a["case_id"], a["arm"]) for a in expected_attempts
    ]:
        raise ValueError("Exact_causal_condition_matrix_required")
    row_keys = {(r["case_id"], r["arm"]) for r in rows}
    if len(row_keys) != len(rows) or row_keys != {
        (a["case_id"], a["arm"]) for a in attempts if a["status"] == "completed"
    }:
        raise ValueError("Actual_once_per_available_condition_required")
    if not typed_equal(
        values["baselines.json"], [r for r in rows if r["arm"] == "baseline"]
    ) or not typed_equal(values["responses.json"], [r for r in rows if r["arm"] != "baseline"]):
        raise ValueError("Baseline_intervention_ledger_partition_changed")
    tensors = {
        name: torch.load(run / "artifacts" / (name + ".pt"), map_location="cpu", weights_only=True)
        for name in ("captured_states", "applied_states", "head_inputs", "frozen_posts")
    }
    keys = {r["condition_key"] for r in rows}
    if any(set(tensors[k]) != keys for k in ("captured_states", "applied_states", "head_inputs")):
        raise ValueError("Every_actual_generation_tensor_evidence_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        checkpoint = hf_hub_download(
            scanner.SAE_REPO, "layer55.sae.pt", revision=scanner.SAE_REVISION, local_files_only=True
        )
    sae, sae_receipt = scanner.load_local_pinned_sae(checkpoint)
    if not typed_equal(values["sae_checkpoint_receipt.json"], sae_receipt):
        raise ValueError("Actual_pinned_SAE_receipt_changed")
    directions = {
        fid: anchors["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(anchors["feature_ids"].tolist())
    }
    for fid, direction in directions.items():
        if not torch.equal(direction, sae.W_dec[:, fid]):
            raise ValueError("Actual_pinned_SAE_decoder_column_changed")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    cases = {c["case_id"]: c for c in asset["cases"]}
    geometries = values["control_receipts.json"]
    if (
        set(values["sparse_activations.json"]) != set(cases)
        or set(geometries) != set(cases)
        or set(tensors["frozen_posts"]) != set(cases)
    ):
        raise ValueError("Every_recipient_own_encoding_and_physical_geometry_required")
    for cid, case in cases.items():
        baseline = lookup[cid, "baseline"]
        initial = tensors["captured_states"][cid + ":baseline"]
        science.verify_baseline(
            baseline,
            {"h0": initial, "head_input": tensors["head_inputs"][cid + ":baseline"]},
            asset["source_OFF_rows"].get(cid),
            anchors["h0_by_case"].get(cid, initial),
            anchors["head_input_by_case"].get(cid),
        )
        encoding = scanner.canonical_encode(initial, sae)
        if not typed_equal(encoding, values["sparse_activations.json"][cid]):
            raise ValueError("Actual_own_canonical_encoding_changed")
        actual_posts, actual_receipts = science.make_posts(
            initial, encoding, asset["banks"], directions, anchors["RD_directions"]
        )
        if not tensor_tree_equal(actual_posts, tensors["frozen_posts"][cid]) or not typed_equal(
            actual_receipts, geometries[cid]
        ):
            raise ValueError("Actual_BF16_physical_edits_or_norm_controls_changed")
        for attempt in (a for a in attempts if a["case_id"] == cid):
            arm = attempt["arm"]
            expected_status = (
                "completed"
                if arm == "baseline" or actual_receipts[arm]["available"]
                else "unavailable"
            )
            if attempt["status"] != expected_status:
                raise ValueError("Unavailable_and_noop_denominators_cannot_be_dropped")
            if arm != "baseline" and not typed_equal(
                attempt["control_geometry"], actual_receipts[arm]
            ):
                raise ValueError("Actual_attempt_control_geometry_changed")
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        case = cases[cid]
        audit_row(
            row,
            case,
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
            raise ValueError("Actual_physical_h0_post_identity_changed")
        for field, wanted in (
            ("h0_sha256", tensor_digest(h0)),
            ("observed_post_sha256", tensor_digest(actual)),
            ("actual_delta_sha256", tensor_digest(actual.float() - h0.float())),
            ("actual_edit_l2", science.physical_norm(actual.float() - h0.float())),
            ("prefill_capture_count", 1),
            ("applied_prefill_capture_count", 1),
        ):
            if not typed_equal(row.get(field), wanted):
                raise ValueError("Actual_physical_tensor_receipt_changed")
        if arm == "identity":
            baseline = lookup[cid, "baseline"]
            if any(
                not typed_equal(row[field], baseline[field])
                for field in (
                    "raw_text",
                    "generated_token_ids",
                    "prompt_token_ids",
                    "first_head_logits",
                )
            ):
                raise ValueError("Actual_identity_generation_changed")
        if arm != "baseline" and not typed_equal(row["control_geometry"], geometries[cid][arm]):
            raise ValueError("Actual_row_control_geometry_changed")
    runtime = values["runtime.json"]
    verify_source_model(values["model_proof.json"], asset)
    if (
        not typed_equal(runtime["model_proof"], values["model_proof.json"])
        or runtime.get("encoder_algorithm") != scanner.ALGORITHM
        or runtime.get("head_precision_cross_performed") is not False
    ):
        raise ValueError("Actual_native_runtime_model_and_encoder_protocol_changed")
    initial, final = runtime["loaded_initial_weight_snapshot"], runtime["final_weight_snapshot"]
    if not typed_equal(initial, final) or initial.get("head_dtype") != "torch.bfloat16":
        raise ValueError("Native_BF16_whole_named_weight_restoration_failed")
    if asset["source_named_weight_snapshot"] is not None and not typed_equal(
        initial, asset["source_named_weight_snapshot"]
    ):
        raise ValueError("Historical_named_weight_continuity_gate_failed")
    if runtime["restoration"].get("passed") is not True or runtime.get("failure") is not None:
        raise ValueError("Successful_hook_and_tensor_restoration_required")
    if not typed_equal(runtime["restoration"].get("snapshot"), initial):
        raise ValueError("Actual_restoration_snapshot_changed")
    complete = values["progress.json"].get("stage") == "complete"
    recounted = science.evaluate(
        rows,
        attempts,
        asset,
        completed=complete,
        identity=True,
        source=True,
        weights=True,
        restoration=True,
    )
    if not typed_equal(recounted, values["summary.json"]) or not recounted["causal_protocol_gate"]:
        raise ValueError("FULL_causal_scientific_recount_gate_failed")
    if values["progress.json"].get("completed") != len(attempts) or values["progress.json"].get(
        "total"
    ) != len(attempts):
        raise ValueError("FULL_causal_progress_denominator_changed")
    return {
        **recounted,
        "status": "verified_FULL_native_BF16_type_bank_causal_development",
        "run_directory": run.relative_to(root).as_posix(),
        "run_name": config["run"]["name"],
        "archive_sha256": receipt["archive_sha256"],
        "bundle_id": asset["bundle_id"],
        "DISC_pair_ids_tested": sorted(
            {c["pair_id"] for c in asset["cases"] if c["split"] == "discovery"}
        ),
        "case_ids_tested": sorted(cases),
        "FULL_all_member_hashes_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("discovery_causal", "conditional_whole_family_validation"),
        default="discovery_causal",
    )
    parser.add_argument("--validated-run", action="append", default=[])
    parser.add_argument("--analyze-run")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.analyze_run:
        result = audit_run(args.analyze_run, checkpoint=args.checkpoint, plan=plan, state=state)
        atomic_json(Path(args.analyze_run) / "analysis.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.bundle_dir is None:
        print(
            json.dumps(
                {
                    "status": "waiting_scanner_bundle",
                    "proposals": 0,
                    "queue_writes": 0,
                    "GPU_calls": 0,
                }
            )
        )
        return
    files, jobs, status = build_inputs(
        args.bundle_dir,
        checkpoint=args.checkpoint,
        stage=args.stage,
        validated_runs=args.validated_run,
        plan=plan,
        state=state,
    )
    proposal_path = (
        "experiments/plans/" + science.PREFIX + planner.digest(encoded(status))[:12] + ".json"
    )
    if args.prepare and jobs:
        for path, raw in files.items():
            save_fixed(ROOT / path, raw)
        save_fixed(ROOT / proposal_path, encoded({"version": 1, "jobs": jobs, **status}))
    print(
        json.dumps(
            {
                **status,
                "prepared": args.prepare and bool(jobs),
                "proposal_path": proposal_path if jobs else None,
                "files": list(files),
                "jobs": jobs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

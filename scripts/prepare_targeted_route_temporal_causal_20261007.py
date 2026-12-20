"""Pure temporal30 proposal and exact FULL, own-trajectory CPU audit."""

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

from experiments.jobs import targeted_route_temporal_causal as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts import (  # noqa: E402
    prepare_targeted_type_bank_generic_causal_budget_v3_20261007 as source_builder,
)
from scripts.append_greedy_cat_component_precision_20261006 import tensor_tree_equal  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402
from scripts.append_greedy_strength_precision_curve_20261006 import verify_full_bundle  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_route_temporal_causal.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_temporal_causal_20261007.py"
SOURCE_RUN = (
    "results/runs/20261007-040805_"
    "research_20261007_targeted_type_bank_generic_causal_budget_v3_L55_ffae82b67706_c01"
)
SOURCE_JOB_SHA = "f16437e30bac391c36b29130e92d96e7b9f0a748e21a5d3777a61b17049dfcf1"
SOURCE_HELPER_SHA = "d1fe79853ff532f18ca79c700c8a982f1e8b90d926d07c60244551fbb5d36d82"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *source_builder.SOURCE_CLOSURE)))
REQUIRED = (
    "config_snapshot.json",
    "original_cohort.json",
    "case_metadata.json",
    "provenance_validation.json",
    "runtime.json",
    "summary.json",
    "progress.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "trajectory_ledger.json",
    "baselines.json",
    "responses.json",
    "model_proof.json",
    "sae_checkpoint_receipt.json",
    "artifact_manifest.json",
)
encoded, digest, core = source_builder.encoded, source_builder.digest, source_builder.core
base = science.base


def verify_support(root=ROOT):
    source_builder.verify_frozen_support(root)
    for path, sha in (
        (source_builder.JOB_PATH, SOURCE_JOB_SHA),
        (source_builder.SCRIPT_PATH, SOURCE_HELPER_SHA),
    ):
        if core.file_sha(Path(root) / path) != sha:
            raise ValueError("Frozen_prefill_only_V3_support_changed")


def read_source(run_dir=SOURCE_RUN, *, root=ROOT, checkpoint=None, plan=None, state=None):
    """No partial source, scanner ranking, numerical retry or virtual success."""
    root = Path(root).resolve()
    run = source_builder.planner.repository_run(run_dir, root)
    if run != (root / SOURCE_RUN).resolve():
        raise ValueError("Only_predeclared_actual_route_prefill_V3_source")
    verify_support(root)
    proof = source_builder.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if (
        proof.get("causal_protocol_gate") is not True
        or proof.get("job") != science.source.JOB
        or not typed_equal(proof.get("layer"), 55)
        or not typed_equal(proof.get("n_planned_conditions"), 21)
    ):
        raise ValueError("Actual_complete_prefill_only_V3_science_gate_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    old, anchors = source_builder.load_inputs(config, root=root)
    values, hashes, receipt = verify_full_bundle(run, source_builder.REQUIRED)
    runtime = values["runtime.json"]
    initial = runtime["loaded_initial_weight_snapshot"]
    if (
        not typed_equal(initial, runtime["final_weight_snapshot"])
        or runtime["restoration"].get("passed") is not True
        or initial.get("head_dtype") != "torch.bfloat16"
    ):
        raise ValueError("Actual_V3_native_named_weight_continuity_required")
    bank = base.bank_arms(old["banks"])["K24"]
    if not typed_equal(bank.get("actual_width"), 24) or len(bank["feature_ids"]) != 24:
        raise ValueError("Exact_frozen_K24_own_layer_bank_required")
    cases = old["cases"]
    expected = {science.source.PAIR_ID + "__" + c for c in ("trap", "clean", "counterfactual")}
    if len(cases) != 3 or {c["case_id"] for c in cases} != expected:
        raise ValueError("Exact_DISC_pair_and_changed_premise_CF_required")
    rows = {r["case_id"]: r for r in values["baselines.json"]}
    captured = torch.load(
        run / "artifacts/captured_states.pt", weights_only=True, map_location="cpu"
    )
    heads = torch.load(run / "artifacts/head_inputs.pt", weights_only=True, map_location="cpu")
    current = copy.deepcopy(anchors)
    current["h0_by_case"] = {cid: captured[cid + ":baseline"] for cid in sorted(expected)}
    current["head_input_by_case"] = {cid: heads[cid + ":baseline"] for cid in sorted(expected)}
    source = {
        "run_directory": SOURCE_RUN,
        "run_name": old["run_name"],
        "archive_sha256": receipt["archive_sha256"],
        "config_sha256": core.file_sha(run / "config.toml"),
        "source_zip_sha256": core.file_sha(run / "source.zip"),
        "artifact_file_sha256": hashes,
        "scientific_proof_sha256": digest(encoded(proof)),
        "source_actual_generated_conditions": proof["n_generated_conditions"],
        "source_condition_slots": proof["n_planned_conditions"],
        "source_aliases": proof["n_aliased_conditions"],
        "source_new_generations": 0,
    }
    references = [
        r
        for r in values["response_ledger.json"]
        if r["arm"] in ("K24", *("RD_" + str(s) for s in science.SEEDS))
    ]
    if len(rows) != 3 or len(references) != 12:
        raise ValueError("Three_native_baselines_and_12_old_prefill_references_required")
    return old, current, rows, bank, initial, source, references


def recipe_asset(old, anchors, rows, bank, initial, source, references, *, root=ROOT):
    name = science.PREFIX + source["archive_sha256"][:12]
    return {
        "schema_version": 1,
        "run_name": name,
        "evaluation_role": science.ROLE,
        "cases": copy.deepcopy(old["cases"]),
        "source_asset": copy.deepcopy(old),
        "source_run": source,
        "source_baselines": rows,
        "old_prefill_references": references,
        "bank": bank,
        "alpha": science.ALPHA,
        "layer_zero_based": 55,
        "phases": list(science.PHASES),
        "RD_seeds": list(science.SEEDS),
        "expected_condition_slots": 30,
        "expected_baselines": 3,
        "old_prefill_reference_new_generations": 0,
        "model_manifest": old["model_manifest"],
        "source_named_weight_snapshot": initial,
        "historical_original_behavior_named_snapshot": old["source_named_weight_snapshot"],
        "named_snapshot_scope": "current_completed_V3_not_older_behavior_metadata",
        "sae_checkpoint_receipt": old["sae_checkpoint_receipt"],
        "encoder_protocol": old["encoder_protocol"],
        "decoder_sha256": tensor_digest(anchors["decoder_vectors"]),
        "source_code_sha256": {p: core.file_sha(Path(root) / p) for p in SOURCE_CLOSURE},
        "feature_selection_allowed": False,
        "strength_search_allowed": False,
        "output_token_trigger_allowed": False,
        "J_direction_used": False,
        "interpretation_limit": science.LIMIT,
    }


def validate_asset(asset, anchors, *, root=ROOT):
    if (
        asset.get("evaluation_role") != science.ROLE
        or not typed_equal(asset.get("layer_zero_based"), 55)
        or not typed_equal(asset.get("alpha"), science.ALPHA)
        or not typed_equal(asset.get("phases"), list(science.PHASES))
        or not typed_equal(asset.get("RD_seeds"), list(science.SEEDS))
        or not typed_equal(asset.get("expected_condition_slots"), 30)
        or not typed_equal(asset.get("old_prefill_reference_new_generations"), 0)
        or any(
            asset.get(k) is not False
            for k in (
                "feature_selection_allowed",
                "strength_search_allowed",
                "output_token_trigger_allowed",
                "J_direction_used",
            )
        )
    ):
        raise ValueError("Frozen_position_only_temporal_protocol_required")
    old = asset["source_asset"]
    source_builder.validate_asset_anchors(old, anchors, root=root)
    if (
        not typed_equal(asset["cases"], old["cases"])
        or not typed_equal(asset["bank"], base.bank_arms(old["banks"])["K24"])
        or not typed_equal(asset["encoder_protocol"], old["encoder_protocol"])
        or not typed_equal(asset["model_manifest"], old["model_manifest"])
        or not typed_equal(asset["sae_checkpoint_receipt"], old["sae_checkpoint_receipt"])
        or asset["decoder_sha256"] != tensor_digest(anchors["decoder_vectors"])
        or asset["run_name"] != science.PREFIX + asset["source_run"]["archive_sha256"][:12]
        or len(asset["run_name"]) > 70
    ):
        raise ValueError("Same_source_cases_bank_decoder_model_and_short_name_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE) or any(
        core.file_sha(Path(root) / p) != s for p, s in asset["source_code_sha256"].items()
    ):
        raise ValueError("Frozen_temporal_source_closure_changed")
    if asset["source_named_weight_snapshot"].get("head_dtype") != "torch.bfloat16":
        raise ValueError("Source_current_native_BF16_named_snapshot_required")
    return asset, anchors


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = source_builder.config_for(
        asset["source_asset"], asset_path, raw, anchor_path, anchor_raw
    )
    config["run"] = {"name": asset["run_name"], "job": science.JOB}
    config["causal"].update(
        stage="temporal_coverage_diagnostic",
        maximum_condition_slots=30,
        alpha=1.25,
        phases=list(science.PHASES),
        first_token_J_selection=False,
        first_token_value_trigger=False,
        trajectory_RD_norm_scope="this_trajectory_hypothetical_own_K24",
    )
    for key, path in (("job_source", JOB_PATH), ("builder_source", SCRIPT_PATH)):
        config["provenance"][key + "_path"] = path
        config["provenance"][key + "_sha256"] = asset["source_code_sha256"][path]
    return config


def load_inputs(config, *, root=ROOT):
    verify_support(root)
    p = config["provenance"]
    raw, pt = ((Path(root) / p[k]).read_bytes() for k in ("cohort_path", "anchor_path"))
    if digest(raw) != p["cohort_sha256"] or digest(pt) != p["anchor_sha256"]:
        raise ValueError("Frozen_temporal_inputs_SHA_changed")
    asset = json.loads(raw)
    anchors = torch.load(io.BytesIO(pt), weights_only=True, map_location="cpu")
    if not typed_equal(config, config_for(asset, p["cohort_path"], raw, p["anchor_path"], pt)):
        raise ValueError("Exact_temporal_generation_recipe_required")
    return validate_asset(asset, anchors, root=root)


def verify_baseline(row, events, tensors, asset, anchors):
    cid = row["case_id"]
    base.verify_baseline(
        row,
        {"h0": tensors[0]["h0"], "head_input": tensors[0]["head_input"]},
        asset["source_baselines"][cid],
        anchors["h0_by_case"][cid],
        anchors["head_input_by_case"][cid],
    )
    science.validate_trajectory_tokens(row, events)
    return True


def verify_identity(row, events, tensors, baseline, baseline_events, baseline_tensors):
    for k in ("raw_text", "generated_token_ids", "prompt_token_ids", "first_head_logits"):
        if not typed_equal(row[k], baseline[k]):
            raise ValueError("Native_identity_whole_answer_or_firsthead_changed")
    if len(events) != len(baseline_events) or not tensor_tree_equal(tensors, baseline_tensors):
        raise ValueError("Native_identity_entire_actual_trajectory_changed")
    for actual, expected in zip(events, baseline_events, strict=True):
        if not typed_equal(
            {k: v for k, v in actual.items() if k != "control_geometry"},
            {k: v for k, v in expected.items() if k != "control_geometry"},
        ):
            raise ValueError("Native_identity_observed_forward_chain_changed")
    return True


def build_inputs(*, source_run=SOURCE_RUN, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    if not (root / source_run / "artifacts.zip").is_file():
        return {}, [], {"status": "waiting_actual_prefill_V3_FULL", "proposals": 0}
    old, anchors, rows, bank, initial, source, references = read_source(
        source_run, root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    asset = recipe_asset(old, anchors, rows, bank, initial, source, references, root=root)
    validate_asset(asset, anchors, root=root)
    name = asset["run_name"]
    ap, pp, cp = (
        "experiments/assets/" + name + ".json",
        "experiments/assets/" + name + ".pt",
        "experiments/configs/" + name + ".toml",
    )
    raw, buffer = encoded(asset), io.BytesIO()
    torch.save(anchors, buffer)
    pt = buffer.getvalue()
    if (root / pp).exists():
        previous = (root / pp).read_bytes()
        if not tensor_tree_equal(
            torch.load(io.BytesIO(previous), weights_only=True, map_location="cpu"), anchors
        ):
            raise ValueError("Existing_temporal_anchor_is_immutable")
        pt = previous
    config = config_for(asset, ap, raw, pp, pt)
    files = {
        ap: raw,
        pp: pt,
        "experiments/configs/" + name + ".toml": source_builder.render_toml(config).encode(),
    }
    for p, data in files.items():
        if (root / p).exists() and (root / p).read_bytes() != data:
            raise ValueError("Existing_temporal_proposal_is_immutable")
    entry = job(name, cp, science.LIMIT, timeout=3600)
    entry.update(
        depends_on=[],
        min_remaining_seconds=1200,
        evaluation_role=science.ROLE,
        expected_unique_inputs=3,
        expected_condition_slots=30,
        source_run_directory=source_run,
        source_full_preconditions_validated_at_prepare=True,
        layer_zero_based=55,
        feature_selection_allowed=False,
    )
    entry["analysis"] = [
        {
            "argv": [
                source_builder.base_builder.NATIVE_PYTHON,
                SCRIPT_PATH,
                "--analyze-run",
                "{run_dir}",
                "--queue",
                source_builder.base_builder.AUDIT_QUEUE,
                "--state",
                source_builder.base_builder.AUDIT_STATE,
            ],
            "timeout_seconds": 900,
        }
    ]
    return (
        files,
        [entry],
        {
            "status": "frozen_temporal30_proposal",
            "proposals": 1,
            "GPU_calls": 0,
            "queue_writes": 0,
            "source_prefill_new_generations": 0,
        },
    )


def verify_source_link(asset, anchors, *, root=ROOT, checkpoint=None, plan=None, state=None):
    old, current, rows, bank, initial, source, references = read_source(
        asset["source_run"]["run_directory"],
        root=root,
        checkpoint=checkpoint,
        plan=plan,
        state=state,
    )
    expected = recipe_asset(old, current, rows, bank, initial, source, references, root=root)
    if not typed_equal(asset, expected) or not tensor_tree_equal(anchors, current):
        raise ValueError("Fresh_actual_prefill_only_source_proof_changed")


def check_logits(row, logits):
    saved = row["first_head_logits"]
    a, b = saved["correct_first_token_id"], saved["lure_first_token_id"]
    if (
        type(a) is not int
        or type(b) is not int
        or not 0 <= a < logits.numel()
        or not 0 <= b < logits.numel()
    ):
        raise ValueError("Actual_firstlogit_token_coordinates_required")
    for k, v in (
        ("correct_first_logit", float(logits[a])),
        ("lure_first_logit", float(logits[b])),
        ("global_max_logit", float(logits.max())),
        ("global_argmax_token_id", int(logits.argmax())),
    ):
        if not typed_equal(saved.get(k), v):
            raise ValueError("Actual_raw_BF16_head_summary_changed")


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = source_builder.planner.repository_run(run_dir, root)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verify_full_bundle(run, REQUIRED)
    asset, anchors = load_inputs(config, root=root)
    validate_provenance_assets(config, root)
    verify_source_link(asset, anchors, root=root, checkpoint=checkpoint, plan=plan, state=state)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != asset["run_name"]
        or manifest.get("job") != science.JOB
        or not typed_equal(manifest.get("job_returncode"), 0)
        or manifest.get("remote_run_dir")
        != config["remote"]["output_root"] + "/" + asset["run_name"]
    ):
        raise ValueError("Actual_temporal_remote_job_identity_required")
    for name, expected in (
        ("config_snapshot.json", config),
        ("original_cohort.json", asset),
        ("case_metadata.json", asset["cases"]),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Frozen_temporal_source_recipe_changed")
    with zipfile.ZipFile(run / "source.zip") as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Unique_CRC_valid_temporal_sourceZIP_required")
        paths = (
            *asset["source_code_sha256"],
            config["provenance"]["cohort_path"],
            config["provenance"]["anchor_path"],
        )
        for path in paths:
            if z.namelist().count(path) != 1 or z.read(path) != (root / path).read_bytes():
                raise ValueError("Uploaded_frozen_temporal_code_or_input_changed")
        cp = "experiments/configs/" + asset["run_name"] + ".toml"
        if z.namelist().count(cp) != 1 or z.read(cp) != (run / "config.toml").read_bytes():
            raise ValueError("Uploaded_exact_temporal_config_required")
    saved = torch.load(run / "artifacts/source_anchors.pt", weights_only=True, map_location="cpu")
    if not tensor_tree_equal(saved, anchors):
        raise ValueError("Archived_temporal_source_anchor_changed")
    rows, attempts, traces = (
        values[n] for n in ("response_ledger.json", "attempt_ledger.json", "trajectory_ledger.json")
    )
    expected = science.planned_attempts(asset["cases"])
    if (
        not isinstance(rows, list)
        or not isinstance(attempts, list)
        or len(rows) != 30
        or not typed_equal(attempts, [{**a, "status": "completed"} for a in expected])
        or [(r.get("case_id"), r.get("arm")) for r in rows]
        != [(a["case_id"], a["arm"]) for a in expected]
    ):
        raise ValueError("Exact_30_actual_unique_condition_matrix_required")
    states = torch.load(
        run / "artifacts/trajectory_states.pt", weights_only=True, map_location="cpu"
    )
    keys = {r["condition_key"] for r in rows}
    if len(keys) != 30 or set(traces) != keys or set(states) != keys:
        raise ValueError("Every_actual_generation_trajectory_required")
    if checkpoint is None:
        from huggingface_hub import hf_hub_download

        pin = asset["sae_checkpoint_receipt"]
        checkpoint = hf_hub_download(
            pin["repo_id"], pin["filename"], revision=pin["revision"], local_files_only=True
        )
    sae, pin = science.own.load_local_layer_sae(checkpoint, 55, science.own.load_manifest(root))
    if not typed_equal(pin, asset["sae_checkpoint_receipt"]) or not typed_equal(
        pin, values["sae_checkpoint_receipt.json"]
    ):
        raise ValueError("Same_official_L55_SAE_checkpoint_required")
    directions = {
        fid: anchors["decoder_vectors"][:, i].contiguous()
        for i, fid in enumerate(anchors["feature_ids"].tolist())
    }
    if any(not torch.equal(v, sae.W_dec[:, fid]) for fid, v in directions.items()):
        raise ValueError("Own_current_L55_decoder_namespace_changed")
    cases = {c["case_id"]: c for c in asset["cases"]}
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    for row in rows:
        cid, arm, key = row["case_id"], row["arm"], row["condition_key"]
        if key != cid + ":" + arm:
            raise ValueError("Exact_temporal_condition_key_required")
        events, tensors = traces[key], states[key]
        science.validate_trajectory_tokens(row, events)
        if len(tensors) != len(events):
            raise ValueError("All_observed_forward_tensors_required")
        phase, kind = (arm, "identity") if arm in ("baseline", "identity") else arm.split(":")
        for step, (event, saved) in enumerate(zip(events, tensors, strict=True)):
            if set(saved) != {"h0", "post", "head_input", "raw_head_logits"}:
                raise ValueError("Exact_temporal_observed_tensor_inventory_required")
            h0, actual, head, logits = (
                saved[k] for k in ("h0", "post", "head_input", "raw_head_logits")
            )
            for t in (h0, actual, head):
                base.checked_vector(t, torch.bfloat16)
            if (
                logits.dtype != torch.bfloat16
                or logits.ndim != 1
                or logits.numel() != asset["source_named_weight_snapshot"]["head_shape"][0]
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Every_native_raw_BF16_head_required")
            post, geometry = science.step_post(
                h0,
                phase=phase,
                arm=kind,
                step=step,
                sae=sae,
                bank=asset["bank"],
                directions=directions,
                random_directions=anchors["RD_directions"],
            )
            saved_geo = event["control_geometry"]
            seconds = saved_geo.get("encoding_seconds")
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Actual_nonnegative_encoding_timing_required")
            if (
                post is None
                or not torch.equal(actual, post)
                or not typed_equal(
                    {k: v for k, v in saved_geo.items() if k != "encoding_seconds"},
                    {k: v for k, v in geometry.items() if k != "encoding_seconds"},
                )
            ):
                raise ValueError("Own_trajectory_signed_encoding_or_BF16_norm_edit_changed")
            wanted = {
                "h0_sha256": tensor_digest(h0),
                "post_sha256": tensor_digest(actual),
                "applied_observation_sha256": tensor_digest(actual),
                "actual_delta_sha256": tensor_digest(actual.float() - h0.float()),
                "head_input_sha256": tensor_digest(head),
                "raw_head_logits_sha256": tensor_digest(logits),
            }
            if any(not typed_equal(event.get(k), v) for k, v in wanted.items()):
                raise ValueError("Actual_temporal_observer_or_head_tensor_SHA_changed")
        if not torch.equal(tensors[0]["h0"], anchors["h0_by_case"][cid]):
            raise ValueError("Actual_every_condition_source_prefill_h0_required")
        audit_row(
            row,
            {**cases[cid], "family": cases[cid]["primary_type"], "evaluation_role": science.ROLE},
            config,
            {"head_input": tensors[0]["head_input"], "residuals": {}},
            {cid + "::OFF": row["prompt_token_ids"]},
        )
        check_logits(row, tensors[0]["raw_head_logits"])
        for k, v in (
            ("temporal_phase", phase),
            ("layer_zero_based", 55),
            ("trajectory_forward_calls", len(events)),
            ("generation_calls", 1),
            ("first_token_value_used_to_trigger", False),
            ("temporal_endpoint", "native_whole_generated_answer_not_logit_direction"),
            ("encoding_seconds", sum(e["control_geometry"]["encoding_seconds"] for e in events)),
            ("nonzero_edit_steps", sum(e["control_geometry"]["actual_l2"] > 0 for e in events)),
            (
                "zero_edit_steps",
                sum(
                    e["control_geometry"]["applied"] and e["control_geometry"]["actual_l2"] == 0
                    for e in events
                ),
            ),
            ("unmodified_steps", sum(not e["control_geometry"]["applied"] for e in events)),
        ):
            if not typed_equal(row.get(k), v):
                raise ValueError("Typed_temporal_generation_receipt_changed")
        if arm == "baseline":
            verify_baseline(row, events, tensors, asset, anchors)
        elif arm == "identity":
            b = lookup[cid, "baseline"]
            verify_identity(
                row, events, tensors, b, traces[b["condition_key"]], states[b["condition_key"]]
            )
    for name, expected_rows in (
        ("baselines.json", [r for r in rows if r["arm"] == "baseline"]),
        ("responses.json", [r for r in rows if r["arm"] != "baseline"]),
    ):
        if not typed_equal(values[name], expected_rows):
            raise ValueError("Exact_temporal_response_partitions_required")
    runtime = values["runtime.json"]
    source_builder.base_builder.verify_source_model(
        values["model_proof.json"], asset["source_asset"]
    )
    initial = asset["source_named_weight_snapshot"]
    if (
        runtime.get("evaluation_role") != science.ROLE
        or runtime.get("failure") is not None
        or not typed_equal(runtime.get("model_proof"), values["model_proof.json"])
        or not typed_equal(runtime.get("loaded_initial_weight_snapshot"), initial)
        or not typed_equal(runtime.get("final_weight_snapshot"), initial)
        or runtime.get("head_precision_cross_performed") is not False
        or runtime.get("conditional_generation_target_or_J_used") is not False
        or runtime["restoration"].get("passed") is not True
        or not typed_equal(runtime["restoration"].get("snapshot"), initial)
    ):
        raise ValueError("Actual_native_weight_policy_and_restoration_required")
    summary = science.evaluate(
        rows,
        attempts,
        complete=True,
        identity=True,
        source_parity=True,
        weights=True,
        restoration=True,
    )
    progress = values["progress.json"]
    if (
        not typed_equal(summary, values["summary.json"])
        or not summary["causal_protocol_gate"]
        or progress.get("stage") != "complete"
        or not typed_equal(progress.get("total"), 30)
        or not typed_equal(progress.get("completed"), 30)
        or not typed_equal(receipt.get("baseline_rows"), 3)
        or not typed_equal(receipt.get("intervention_rows"), 27)
    ):
        raise ValueError("Exact_COMPLETE_temporal30_counts_and_wholeanswer_recount_required")
    marker = (
        f"DONE route temporal: 30/30 actual generations; {summary['forward_calls']} native forwards"
    )
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Actual_complete_restored_temporal_DONE_required")
    return {
        **summary,
        "status": "verified_FULL_fixed_K24_temporal_coverage_diagnostic",
        "run_name": asset["run_name"],
        "run_dir": str(run),
        "job": science.JOB,
        "layer": 55,
        "archive_sha256": receipt["archive_sha256"],
        "artifact_file_sha256": hashes,
        "source_prefill_reference_new_generations": 0,
        "counts": {
            "cases": 3,
            "baselines": 3,
            "interventions": 27,
            "planned_conditions": 30,
            "aliases": 0,
            "unavailable": 0,
            "invalid_numeric": sum(r["valid_complete_answer"] is not True for r in rows),
            "truncated": sum(r["hit_max_tokens"] is True for r in rows),
        },
        "summary": summary,
        "FULL_all_member_hashes_verified": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", default=SOURCE_RUN)
    p.add_argument("--checkpoint")
    p.add_argument("--queue", type=Path)
    p.add_argument("--state", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--proposal-path", type=Path)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--audit-run", type=Path)
    actions.add_argument("--analyze-run", type=Path)
    args = p.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    if args.audit_run or args.analyze_run:
        result = audit_run(
            args.audit_run or args.analyze_run, checkpoint=args.checkpoint, plan=plan, state=state
        )
        if args.analyze_run:
            atomic_json((args.analyze_run / "analysis.json"), result)
    else:
        files, jobs, status = build_inputs(
            source_run=args.source_run, checkpoint=args.checkpoint, plan=plan, state=state
        )
        if args.prepare:
            for path, raw in files.items():
                save_fixed(ROOT / path, raw)
        result = {
            **status,
            "new_jobs": jobs,
            "applied": False,
            "proposed_files": {p: {"sha256": digest(b), "bytes": len(b)} for p, b in files.items()},
        }
        if args.proposal_path:
            if not args.prepare:
                p.error("--proposal-path requires --prepare")
            save_fixed(args.proposal_path, encoded(result))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

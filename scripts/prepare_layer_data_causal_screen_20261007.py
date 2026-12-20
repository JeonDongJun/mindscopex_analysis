"""Pure four-model OFF100 proposals and strict FULL paired-state grid auditing.

No generation, SAE load, API request or queue mutation happens in this helper.
Source results are provenance in the frozen dataset, never remote dependencies.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import layer_data_causal_screen_20261007 as science  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from scripts import build_layer_data_expansion_20261007 as dataset  # noqa: E402
from scripts import prepare_targeted_earlier_residual_layer_grid_20261007 as earlier  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import render_toml  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.append_targeted_multimodel_behavior_20261007 import audit_row  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

native = science.native
JOB_PATH = "experiments/jobs/layer_data_causal_screen_20261007.py"
SCRIPT_PATH = "scripts/prepare_layer_data_causal_screen_20261007.py"
DATASET_PATH = dataset.ASSET_PATH
DATASET_SHA = "b3e915d79d66bd8ca78dff4f776aa3191a2d763d16318117714e7290c8977d37"
MANIFEST_PATH = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
MANIFEST_SHA = "03b22aa4c5d1cc1c6c41d7cab9c215d911568566456a45c416189dce06e013f0"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
SOURCE_CLOSURE = tuple(
    dict.fromkeys(
        (
            *earlier.SOURCE_CLOSURE,
            "experiments/jobs/targeted_multimodel_behavior_v2.py",
            "scripts/build_layer_data_expansion_20261007.py",
            JOB_PATH,
            SCRIPT_PATH,
        )
    )
)
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "model_manifest.json",
    "model_proof.json",
    "runtime.json",
    "baselines.json",
    "responses.json",
    "response_ledger.json",
    "attempt_ledger.json",
    "control_receipts.json",
    "progress.json",
    "summary.json",
    "artifact_manifest.json",
)
TENSORS = ("prefill_states.pt", "edited_states.pt")
STATUS = "verified_FULL_native_layer_data_screen"


def encoded(value):
    return dataset.encoded(value)


def random_directions(hidden_size):
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("Positive_integer_hidden_size_required")
    result = {}
    for seed in science.support.frozen.SEEDS:
        rng = random.Random(seed)
        vector = torch.tensor(
            [rng.gauss(0.0, 1.0) for _ in range(hidden_size)], dtype=torch.float32
        )
        norm = math.sqrt(math.fsum(x * x for x in vector.tolist()))
        result[seed] = (vector / norm).contiguous()
    return result


def run_name(asset):
    core = {k: v for k, v in asset.items() if k != "run_name"}
    key = asset["model_key"].lower().replace("-", "")
    return science.PREFIX + key + "_" + dataset.digest(encoded(core))[:12]


def config_for(asset, asset_path, asset_raw):
    model_id = asset["model_id"]
    manifest = asset["model_manifest"]
    is27 = model_id == native.MODELS["27B"]
    return {
        "run": {"name": asset["run_name"], "job": science.JOB},
        "model": {
            "id": model_id,
            "revision": manifest["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False],
            "system_prompt": native.SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": asset_path,
            "dataset_path": DATASET_PATH,
            "global_case_count": 100,
            "runtime_suffix": native.SUFFIX,
            "capture_residual_layers": list(science.CAPTURE) if is27 else [],
        },
        "causal": {
            "layers_zero_based": list(science.LAYERS) if is27 else [],
            "alpha": 1.0,
            "max_unique_inputs": 100,
            "maximum_condition_slots": 2890 if is27 else 100,
            "coarse_grid_inputs": 34 if is27 else 0,
            "SAE_loaded": False,
            "reasoning_enabled": False,
            "alpha_search_allowed": False,
            "intervention_scope": "one_layer_last_prompt_token_only"
            if is27
            else "none_behavior_only",
        },
        "provenance": {
            "cohort_path": asset_path,
            "cohort_sha256": dataset.digest(asset_raw),
            "dataset_path": DATASET_PATH,
            "dataset_sha256": DATASET_SHA,
            "model_manifest_path": MANIFEST_PATH,
            "model_manifest_sha256": MANIFEST_SHA,
            "model_revision": manifest["revision"],
            "model_config_sha256": manifest["config_sha256"],
            "job_source_path": JOB_PATH,
            "job_source_sha256": asset["source_code_sha256"][JOB_PATH],
            "builder_source_path": SCRIPT_PATH,
            "builder_source_sha256": asset["source_code_sha256"][SCRIPT_PATH],
            "feature_selection_allowed": False,
            "independent_final_test": False,
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def validate_protocol(asset, raw_dataset, raw_manifest):
    if dataset.digest(raw_dataset) != DATASET_SHA or dataset.digest(raw_manifest) != MANIFEST_SHA:
        raise ValueError("Exact_shared_dataset_and_official_model_manifest_SHA_required")
    source_dataset = json.loads(raw_dataset)
    dataset._basic_validate(source_dataset)
    manifest = json.loads(raw_manifest)["models"][asset.get("model_id", "")]
    is27 = asset["model_id"] == native.MODELS["27B"]
    expected = {
        "schema_version": 1,
        "job": science.JOB,
        "evaluation_role": science.ROLE,
        "dataset_path": DATASET_PATH,
        "dataset_sha256": DATASET_SHA,
        "dataset": source_dataset,
        "model_manifest_path": MANIFEST_PATH,
        "model_manifest_sha256": MANIFEST_SHA,
        "model_manifest": manifest,
        "model_key": next(k for k, v in native.MODELS.items() if v == manifest["id"]),
        "model_id": manifest["id"],
        "layers_zero_based": list(science.LAYERS) if is27 else [],
        "capture_residual_layers": list(science.CAPTURE) if is27 else [],
        "expected_baselines": 100,
        "expected_condition_slots": 2890 if is27 else 100,
        "coarse_grid_inputs": 34 if is27 else 0,
        "SAE_loaded": False,
        "reasoning_enabled": False,
        "alpha": 1.0,
        "feature_selection_allowed": False,
        "independent_final_test": False,
        "source_code_sha256": asset.get("source_code_sha256"),
        "interpretation_limit": science.LIMIT,
    }
    expected["run_name"] = run_name(expected)
    if not typed_equal(asset, expected):
        raise ValueError("Exact_model_specific_frozen_layer_data_protocol_required")
    if set(asset["source_code_sha256"]) != set(SOURCE_CLOSURE) or any(
        not isinstance(sha, str) or len(sha) != 64 for sha in asset["source_code_sha256"].values()
    ):
        raise ValueError("Whole_transitive_source_closure_required")
    cases = native.cases_from_asset(source_dataset)
    planned = science.planned_attempts(cases, manifest["id"])
    if len(planned) != asset["expected_condition_slots"]:
        raise ValueError("Full_prespecified_condition_denominator_required")
    return cases, manifest


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    provenance = config["provenance"]
    raw = (root / provenance["cohort_path"]).read_bytes()
    if dataset.digest(raw) != provenance["cohort_sha256"]:
        raise ValueError("Frozen_protocol_asset_SHA_changed")
    asset = json.loads(raw)
    raw_dataset, raw_manifest = (
        (root / DATASET_PATH).read_bytes(),
        (root / MANIFEST_PATH).read_bytes(),
    )
    cases, manifest = validate_protocol(asset, raw_dataset, raw_manifest)
    if not typed_equal(config, config_for(asset, provenance["cohort_path"], raw)):
        raise ValueError("Exact_native_OFF64_greedy42_config_required")
    for path, sha in asset["source_code_sha256"].items():
        if dataset.digest((root / path).read_bytes()) != sha:
            raise ValueError("Frozen_dependency_source_changed: " + path)
    return asset, cases, manifest


def build_inputs(*, root=ROOT):
    root = Path(root)
    raw_dataset, raw_manifest = (
        (root / DATASET_PATH).read_bytes(),
        (root / MANIFEST_PATH).read_bytes(),
    )
    if dataset.digest(raw_dataset) != DATASET_SHA or dataset.digest(raw_manifest) != MANIFEST_SHA:
        raise ValueError("Exact_immutable_dataset_and_manifest_required")
    source_dataset, manifests = json.loads(raw_dataset), json.loads(raw_manifest)["models"]
    dataset._basic_validate(source_dataset)
    source_hashes = {path: dataset.digest((root / path).read_bytes()) for path in SOURCE_CLOSURE}
    files, jobs = {}, []
    # 27B gets the causal GPU immediately; the others are behavior-only comparators.
    for key in ("27B", "2B", "9B", "35B-A3B"):
        model_id, is27 = native.MODELS[key], key == "27B"
        asset = {
            "schema_version": 1,
            "job": science.JOB,
            "evaluation_role": science.ROLE,
            "dataset_path": DATASET_PATH,
            "dataset_sha256": DATASET_SHA,
            "dataset": source_dataset,
            "model_manifest_path": MANIFEST_PATH,
            "model_manifest_sha256": MANIFEST_SHA,
            "model_manifest": manifests[model_id],
            "model_key": key,
            "model_id": model_id,
            "layers_zero_based": list(science.LAYERS) if is27 else [],
            "capture_residual_layers": list(science.CAPTURE) if is27 else [],
            "expected_baselines": 100,
            "expected_condition_slots": 2890 if is27 else 100,
            "coarse_grid_inputs": 34 if is27 else 0,
            "SAE_loaded": False,
            "reasoning_enabled": False,
            "alpha": 1.0,
            "feature_selection_allowed": False,
            "independent_final_test": False,
            "source_code_sha256": source_hashes,
            "interpretation_limit": science.LIMIT,
        }
        asset["run_name"] = run_name(asset)
        validate_protocol(asset, raw_dataset, raw_manifest)
        name = asset["run_name"]
        ap, cp = "experiments/assets/" + name + ".json", "experiments/configs/" + name + ".toml"
        raw = encoded(asset)
        config = config_for(asset, ap, raw)
        rendered = render_toml(config).encode()
        if not typed_equal(tomllib.loads(rendered.decode()), config):
            raise ValueError("TOML_roundtrip_changed_exact_config")
        for path, content in ((ap, raw), (cp, rendered)):
            if (root / path).exists() and (root / path).read_bytes() != content:
                raise ValueError("Same_name_protocol_inputs_are_immutable")
            files[path] = content
        entry = job(name, cp, science.LIMIT, timeout=14400 if is27 else 3600)
        entry.update(
            evaluation_role=science.ROLE,
            model_key=key,
            model_id=model_id,
            expected_unique_inputs=100,
            expected_baselines=100,
            expected_condition_slots=2890 if is27 else 100,
            expected_max_actual_generations=2890 if is27 else 100,
            max_attempts=1,
            collection_timeout_seconds=600,
            max_collection_attempts=3,
            min_remaining_seconds=1800 if is27 else 900,
            SAE_loaded=False,
            reasoning_enabled=False,
            layers_zero_based=list(science.LAYERS) if is27 else [],
            analysis=[
                {
                    "argv": [CPU_PYTHON, SCRIPT_PATH, "--analyze-run", "{run_dir}"],
                    "timeout_seconds": 3600,
                }
            ],
        )
        jobs.append(entry)
    info = {
        "dataset_path": DATASET_PATH,
        "dataset_sha256": DATASET_SHA,
        "new_jobs": [j["id"] for j in jobs],
        "model_keys": [j["model_key"] for j in jobs],
        "unique_inputs_per_model": 100,
        "27B_condition_slots": 2890,
        "all_planned_conditions": 3190,
        "new_compute_calls": 0,
        "queue_writes": 0,
        "proposed_files": [
            {"path": p, "sha256": dataset.digest(b), "bytes": len(b)} for p, b in files.items()
        ],
    }
    return files, jobs, info


def checked_state(state, hidden_size):
    if (
        not torch.is_tensor(state)
        or state.dtype != torch.bfloat16
        or state.shape != (hidden_size,)
        or not bool(torch.isfinite(state).all())
    ):
        raise ValueError("Exact_finite_native_BF16_state_required")
    return state


def check_model_proof(proof, manifest):
    expected = {
        "model_id": manifest["id"],
        "requested_revision": manifest["revision"],
        "config_sha256": manifest["config_sha256"],
        "verified_snapshot_shards": manifest["shards"],
        "head_dtype": "torch.bfloat16",
        "quantization_applied": False,
        "model_eval": True,
        "parameters_frozen": True,
        "SAE_loaded": False,
    }
    if any(not typed_equal(proof.get(k), v) for k, v in expected.items()):
        raise ValueError("Pinned_native_BF16_model_proof_required")


def check_native_continuity(runtime, model_proof):
    initial = runtime.get("loaded_initial_weight_snapshot")
    final = runtime.get("final_weight_snapshot")
    restoration = runtime.get("restoration", {})
    hooks = runtime.get("initial_hook_inventory")
    if not isinstance(initial, dict) or not isinstance(hooks, dict) or not hooks:
        raise ValueError("Actual_named_weight_and_all_module_hook_inventory_required")
    for key in ("non_head_weights_sha256", "head_weight_sha256", "head_weight_as_bf16_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", initial.get(key, "")):
            raise ValueError("Actual_named_weight_SHA_inventory_required")
    for key in ("head_bias_sha256", "head_bias_as_bf16_sha256"):
        if initial.get(key) is not None and not re.fullmatch(r"[0-9a-f]{64}", initial[key]):
            raise ValueError("Actual_head_bias_SHA_inventory_required")
    if (
        initial.get("head_dtype") != "torch.bfloat16"
        or initial.get("head_weight_sha256") != initial.get("head_weight_as_bf16_sha256")
        or initial.get("head_bias_sha256") != initial.get("head_bias_as_bf16_sha256")
        or type(initial.get("non_head_parameter_elements")) is not int
        or initial["non_head_parameter_elements"] < 0
        or not isinstance(initial.get("head_shape"), list)
        or len(initial["head_shape"]) != 2
        or any(type(x) is not int or x <= 0 for x in initial["head_shape"])
        or not typed_equal(initial, final)
        or not typed_equal(restoration.get("snapshot"), final)
        or restoration.get("passed") is not True
        or restoration.get("attempted") is not False
        or restoration.get("weight_modification_performed") is not False
        or runtime.get("failure") is not None
        or runtime.get("SAE_loaded") is not False
        or runtime.get("head_precision_cross_performed") is not False
        or runtime.get("head_dtype_modified") is not False
        or not typed_equal(runtime.get("model_proof"), model_proof)
        or not typed_equal(hooks, runtime.get("final_hook_inventory"))
    ):
        raise ValueError("Unmodified_native_weights_and_hook_continuity_required")
    elapsed = runtime.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Finite_actual_elapsed_time_required")
    return elapsed


def check_alias(row, state, parent, parent_state, row_positions):
    if (
        parent is None
        or not typed_equal(parent.get("generation_calls"), 1)
        or parent["case_id"] != row["case_id"]
        or parent["layer_zero_based"] != row["layer_zero_based"]
        or row_positions[parent["condition_key"]] >= row_positions[row["condition_key"]]
        or not typed_equal(row.get("generation_calls"), 0)
    ):
        raise ValueError("Alias_requires_prior_actual_same_case_same_layer_parent")
    if any(not torch.equal(state[k], parent_state[k]) for k in ("h0", "actual", "head_input")):
        raise ValueError("Alias_requires_identical_physical_state_and_head")
    for field in (
        "raw_text",
        "generated_token_ids",
        "prompt_token_ids",
        "first_head_logits",
        "decoded_generated_text",
        "first_head_input_sha256",
    ):
        if not typed_equal(row.get(field), parent.get(field)):
            raise ValueError("Alias_cannot_fabricate_new_output_evidence")


def normalized_rows(rows, baseline_lookup):
    result = []
    for raw in rows:
        row = copy.deepcopy(raw)
        baseline = baseline_lookup[row["case_id"]]
        if row["arm"] == "baseline":
            scope = "baseline_behavior"
        elif row["condition"] == "clean":
            scope = "reverse_clean_donor_sensitivity"
        elif row["layer_zero_based"] == 63:
            scope = "direct_readout_control"
        else:
            scope = "forward_steering"
        before_valid = baseline["valid_complete_answer"] is True
        before = before_valid and baseline["answer_label"] == "correct"
        before_wrong = before_valid and baseline["answer_label"] in ("lure", "other")
        after = row["valid_complete_answer"] and row["answer_label"] == "correct"
        row.update(
            unit_id=row.get("unit_id"),
            layer_zero_based=row.get("layer_zero_based"),
            alias_of=row.get("alias_of_condition_key"),
            diagnostic_scope=scope,
            layer_role="direct_readout_control"
            if row.get("layer_zero_based") == 63
            else "upstream_paired_state_diagnostic"
            if row["arm"] != "baseline"
            else "baseline",
            before_answer=baseline["answer"],
            before_correct=bool(before),
            before_valid=before_valid,
            before_wrong=bool(before_wrong),
            after_correct=bool(after),
            corrected=bool(before_wrong and after),
            damaged=bool(before and not after),
            forward_steering_damage=bool(scope == "forward_steering" and before and not after),
            reverse_clean_damage=bool(
                scope == "reverse_clean_donor_sensitivity" and before and not after
            ),
        )
        result.append(row)
    return result


def effect_counts(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] != "baseline":
            key = tuple(
                row[k]
                for k in (
                    "layer_zero_based",
                    "primary_type",
                    "condition",
                    "split",
                    "arm",
                    "diagnostic_scope",
                )
            )
            groups[key].append(row)
    result = []
    for key, group in sorted(groups.items()):
        result.append(
            {
                **dict(
                    zip(
                        (
                            "layer_zero_based",
                            "primary_type",
                            "condition",
                            "split",
                            "arm",
                            "diagnostic_scope",
                        ),
                        key,
                        strict=True,
                    )
                ),
                "condition_views": len(group),
                "unique_case_ids": len({r["case_id"] for r in group}),
                "actual_generations": sum(r["generation_calls"] for r in group),
                "aliases": sum(r["generation_calls"] == 0 for r in group),
                "baseline_wrong": sum(r["before_wrong"] for r in group),
                "baseline_invalid": sum(not r["before_valid"] for r in group),
                "corrected": sum(r["corrected"] for r in group),
                "damaged": sum(r["damaged"] for r in group),
                "forward_steering_damage": sum(r["forward_steering_damage"] for r in group),
                "reverse_clean_damage": sum(r["reverse_clean_damage"] for r in group),
                "invalid": sum(not r["valid_complete_answer"] for r in group),
                "truncated": sum(r["hit_max_tokens"] for r in group),
                "no_op": sum(r.get("actual_edit_l2") == 0.0 for r in group),
            }
        )
    return result


def audit_run(run_dir, *, root=ROOT):
    root, run = Path(root), Path(run_dir)
    config_raw = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_raw.decode())
    asset, cases, manifest = load_inputs(config, root=root)
    values, hashes, receipt = verified_files(run, REQUIRED)
    archived = values["artifact_manifest.json"]
    if (
        archived.get("run_name") != asset["run_name"]
        or archived.get("job") != science.JOB
        or archived.get("remote_run_dir") != "/content/mindscopex_artifacts/" + asset["run_name"]
    ):
        raise ValueError("Exact_remote_run_identity_required")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for name in (*TENSORS, "job.log"):
            if archive.read(name) != (run / "artifacts" / name).read_bytes():
                raise ValueError("Full_tensor_or_log_bytes_mismatch")
            hashes[name] = dataset.digest(archive.read(name))
    source = {
        config["provenance"]["cohort_path"]: (
            root / config["provenance"]["cohort_path"]
        ).read_bytes(),
        DATASET_PATH: (root / DATASET_PATH).read_bytes(),
        MANIFEST_PATH: (root / MANIFEST_PATH).read_bytes(),
        "experiments/configs/" + asset["run_name"] + ".toml": config_raw,
        **{p: (root / p).read_bytes() for p in SOURCE_CLOSURE},
    }
    with zipfile.ZipFile(run / "source.zip") as archive:
        if (
            archive.testzip() is not None
            or len(archive.namelist()) != len(set(archive.namelist()))
            or any(archive.read(p) != b for p, b in source.items())
        ):
            raise ValueError("Actual_uploaded_source_closure_dataset_or_config_changed")
    native.startup.validate_startup_receipt(values["startup_validation.json"])
    for key, expected in (
        ("config_snapshot.json", config),
        ("cohort.json", asset),
        ("case_metadata.json", cases),
        ("model_manifest.json", manifest),
    ):
        if not typed_equal(values[key], expected):
            raise ValueError("Archived_protocol_or_metadata_changed: " + key)
    check_model_proof(values["model_proof.json"], manifest)
    baselines = torch.load(
        run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True
    )
    edited = torch.load(run / "artifacts/edited_states.pt", map_location="cpu", weights_only=True)
    rows, attempts = values["response_ledger.json"], values["attempt_ledger.json"]
    planned = science.planned_attempts(cases, manifest["id"])
    if len(attempts) != len(planned):
        raise ValueError("Whole_prespecified_attempt_inventory_required")
    for attempt, expected in zip(attempts, planned, strict=True):
        if any(
            not typed_equal(attempt.get(k), expected[k]) for k in expected if k != "status"
        ) or attempt.get("status") not in ("completed", "aliased", "unavailable"):
            raise ValueError("Exact_attempt_keys_and_completed_status_required")
    lookup, case_lookup = {r["condition_key"]: r for r in rows}, {c["case_id"]: c for c in cases}
    positions = {r["condition_key"]: i for i, r in enumerate(rows)}
    expected_keys = {a["key"] for a in attempts if a["status"] != "unavailable"}
    expected_row_order = [a["key"] for a in attempts if a["status"] != "unavailable"]
    site_keys = {
        a["key"] for a in attempts if a["arm"] != "baseline" and a["status"] != "unavailable"
    }
    if (
        len(lookup) != len(rows)
        or [r["condition_key"] for r in rows] != expected_row_order
        or set(lookup) != expected_keys
        or set(baselines) != set(case_lookup)
        or set(edited) != site_keys
    ):
        raise ValueError("Whole_unique_row_and_physical_tensor_inventory_required")
    baseline_rows = {r["case_id"]: r for r in rows if r["arm"] == "baseline"}
    if (
        len(baseline_rows) != 100
        or not typed_equal(values["baselines.json"], [r for r in rows if r["arm"] == "baseline"])
        or not typed_equal(values["responses.json"], [r for r in rows if r["arm"] != "baseline"])
    ):
        raise ValueError("Exactly_100_actual_baselines_and_partitioned_responses_required")
    hidden = manifest["hidden_size"]
    for cid, state in baselines.items():
        if set(state) != {"head_input", "residuals"}:
            raise ValueError("Exact_native_baseline_tensor_keys_required")
        checked_state(state["head_input"], hidden)
        for residual in state["residuals"].values():
            checked_state(residual, hidden)
        row = baseline_rows[cid]
        if (
            row["condition_key"] != cid + ":baseline"
            or row["arm"] != "baseline"
            or not typed_equal(row["generation_calls"], 1)
            or row.get("alias_of_condition_key") is not None
        ):
            raise ValueError("Every_baseline_is_one_new_actual_generation")
        audit_row(
            row,
            {**case_lookup[cid], "evaluation_role": science.ROLE},
            config,
            state,
            {cid + "::OFF": row["prompt_token_ids"]},
        )
    units = science.grid_units(cases)
    directions, controls = random_directions(hidden), science.control_cases(cases)
    group_cache, expected_receipts = {}, {}
    for attempt in attempts:
        key, cid, arm = attempt["key"], attempt["case_id"], attempt["arm"]
        if arm == "baseline":
            if attempt["status"] != "completed":
                raise ValueError("Actual_baseline_attempts_cannot_alias")
            continue
        uid, layer = attempt["unit_id"], attempt["layer_zero_based"]
        case, unit = case_lookup[cid], units[uid]
        h0 = baselines[cid]["residuals"][layer]
        cache_key = uid, cid, layer
        if cache_key not in group_cache:
            if cid not in {c["case_id"] for c in unit.values()} | {c["case_id"] for c in controls}:
                raise ValueError("Only_fixed_unit_or_5_10_control_recipients_allowed")
            desired, kind = science.desired_post(case, unit, layer, baselines)
            posts, geometry = science.support.frozen.make_posts(
                h0, desired, directions, donor_case_id=uid + ":" + kind
            )
            group_cache[cache_key] = posts, geometry, kind
            expected_receipts["|".join(map(str, cache_key))] = {"geometry": geometry, "kind": kind}
        posts, geometry, kind = group_cache[cache_key]
        source_arm = "opposite_pair_state" if arm == "paired_state" else arm
        target, control = posts[source_arm], geometry[source_arm]
        if not typed_equal(attempt.get("control_geometry"), control):
            raise ValueError("Attempt_actual_norm_control_geometry_changed")
        if not control["available"]:
            if attempt["status"] != "unavailable" or key in lookup:
                raise ValueError("Unavailable_physical_control_must_remain_in_denominator")
            continue
        if attempt["status"] not in ("completed", "aliased"):
            raise ValueError("Available_control_must_have_actual_or_alias_row")
        row, state = lookup[key], edited[key]
        if set(state) != {"h0", "actual", "head_input"}:
            raise ValueError("Exact_site_physical_tensor_keys_required")
        for value in state.values():
            checked_state(value, hidden)
        if not torch.equal(state["h0"], h0) or not torch.equal(state["actual"], target):
            raise ValueError("Own_prefill_or_realized_replacement_changed")
        delta = state["actual"].float() - h0.float()
        fields = {
            "unit_id": uid,
            "case_id": cid,
            "layer_zero_based": layer,
            "arm": arm,
            "condition_key": key,
            "intervention_kind": kind,
            "control_geometry": control,
            "h0_sha256": tensor_digest(h0),
            "observed_post_sha256": tensor_digest(target),
            "actual_delta_sha256": tensor_digest(delta),
            "actual_edit_l2": science.support.base.physical_norm(delta),
            "prefill_capture_count": 1,
            "applied_prefill_capture_count": 1,
            "module_path": native.native.BLOCK.format(layer=layer),
            "token_position": "last_actual_native_prefill_token",
            "evaluation_role": science.ROLE,
        }
        if any(not typed_equal(row.get(k), v) for k, v in fields.items()):
            raise ValueError("Exact_own_layer_physical_receipts_required")
        if attempt["status"] == "aliased":
            parent = lookup.get(row.get("alias_of_condition_key"))
            check_alias(
                row,
                state,
                parent,
                edited.get(parent["condition_key"]) if parent else None,
                positions,
            )
        elif (
            not typed_equal(row.get("generation_calls"), 1)
            or row.get("alias_of_condition_key") is not None
        ):
            raise ValueError("Completed_condition_requires_one_new_generation")
        if arm == "identity":
            baseline = baseline_rows[cid]
            if (
                not torch.equal(state["actual"], h0)
                or not torch.equal(state["head_input"], baselines[cid]["head_input"])
                or any(
                    not typed_equal(row[k], baseline[k])
                    for k in (
                        "raw_text",
                        "generated_token_ids",
                        "prompt_token_ids",
                        "first_head_logits",
                    )
                )
            ):
                raise ValueError("Each_identity_must_match_baseline_tokens_head_and_logits")
        # The unmodified row says residuals=[] because generate_site uses external
        # before/after hooks. Audit-view fields refer ONLY to the measured h0, never
        # a hypothetical donor vector; all actual-post evidence was checked above.
        if row.get("captured_residual_layers") != [] or row.get("residual_sha256") != {}:
            raise ValueError("Site_generation_internal_capture_contract_changed")
        view = {
            **row,
            "generation_calls": 1,
            "captured_residual_layers": [layer],
            "residual_sha256": {str(layer): tensor_digest(h0)},
        }
        view_config = copy.deepcopy(config)
        view_config["probe"]["capture_residual_layers"] = [layer]
        audit_row(
            view,
            {**case, "evaluation_role": science.ROLE},
            view_config,
            {"head_input": state["head_input"], "residuals": {layer: h0}},
            {cid + "::OFF": row["prompt_token_ids"]},
        )
    if not typed_equal(values["control_receipts.json"], expected_receipts):
        raise ValueError("Whole_fixed_donorcopy_and_RD3_geometry_receipts_required")
    elapsed = check_native_continuity(values["runtime.json"], values["model_proof.json"])
    if values["runtime.json"]["loaded_initial_weight_snapshot"]["head_shape"][1] != hidden:
        raise ValueError("Loaded_head_and_actual_residual_hidden_size_must_agree")
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("total") != len(planned)
        or progress.get("completed") != len(planned)
    ):
        raise ValueError("Complete_full_condition_progress_required")
    summary = science.evaluate(rows, attempts, complete=True, identity=True, restoration=True)
    if summary["causal_protocol_gate"] is not True or not typed_equal(
        summary, values["summary.json"]
    ):
        raise ValueError("Full_scientific_summary_recount_required")
    marker = (
        f"DONE layer data screen: {summary['n_actual_generations']}/{len(planned)} actual; "
        f"{summary['n_aliases']} aliases; {summary['n_unavailable']} unavailable"
    )
    if (
        marker not in (run / "artifacts/job.log").read_text(encoding="utf8")
        or receipt.get("baseline_rows") != 100
        or receipt.get("intervention_rows") != len(values["responses.json"])
    ):
        raise ValueError("Actual_DONE_and_FULL_row_receipt_required")
    report_rows = normalized_rows(rows, baseline_rows)
    return {
        "status": STATUS,
        "run_name": asset["run_name"],
        "model_id": manifest["id"],
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "source_archive_sha256": dataset.digest((run / "source.zip").read_bytes()),
        "dataset_sha256": DATASET_SHA,
        "summary": summary,
        "rows": report_rows,
        "attempts": attempts,
        "attempt_counts": dict(Counter(a["status"] for a in attempts)),
        "layer_effect_counts": effect_counts(report_rows),
        "elapsed_seconds": elapsed,
        "SAE_loaded": False,
        "feature_claim_established": False,
        "reasoning_solvability_verified": False,
        "interpretation_limit": science.LIMIT,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze-run", type=Path)
    args = parser.parse_args(argv)
    if args.analyze_run:
        proof = audit_run(args.analyze_run)
        destination = args.analyze_run / "analysis/layer_data_causal_screen_20261007.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        from experiments.runners.overnight_research import atomic_json

        atomic_json(destination, proof)
        atomic_json(args.analyze_run / "analysis.json", proof)
        print(
            json.dumps(
                {
                    "status": proof["status"],
                    "analysis_path": str(destination),
                    "run_name": proof["run_name"],
                }
            )
        )
    else:
        files, _, info = build_inputs()
        if args.prepare:
            from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed

            for path, raw in files.items():
                save_fixed(ROOT / path, raw)
        print(json.dumps(info, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

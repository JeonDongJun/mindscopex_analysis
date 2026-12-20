"""Freeze a verified source's 68 OFF states; propose four quality jobs, writes0 by default."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as behavior  # noqa: E402
from experiments.jobs import sae_cached_type_preflight as preflight  # noqa: E402
from experiments.jobs import sae_domain_transfer_preflight as original  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from mindscopex_analysis.pinned_qwen35_9b import validate_model_proof  # noqa: E402
from scripts import append_greedy_counterfactual_behavior_20261006 as source_module  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_hagendorff_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    STATE_PATH,
    run_directory,
)
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

ASSET_PATH = "experiments/assets/research_20261006_greedy_9b_cached_type_preflight_source.json"
ANCHOR_PATH = "experiments/assets/research_20261006_greedy_9b_cached_type_preflight_source.pt"
JOB_PATH = "experiments/jobs/sae_cached_type_preflight.py"
HELPER_PATH = "experiments/jobs/sae_domain_transfer_preflight.py"
REQUIRED = (
    "config_snapshot.json",
    "frozen_source.json",
    "baselines.json",
    "responses.json",
    "reconstruction_metrics.json",
    "retained_topk_activations.json",
    "fidelity_checks.json",
    "model_proof.json",
    "runtime.json",
    "sae_provenance.json",
    "decoder_export.json",
    "summary.json",
    "progress.json",
    "provenance_validation.json",
    "artifact_manifest.json",
)
TENSORS = (
    "cached_states.pt",
    "captured_states.pt",
    "applied_states.pt",
    "reconstruction_states_fp32.pt",
    "replacement_states_bf16.pt",
    "retained_decoder.pt",
    "decoder_bank.pt",
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def toml_bytes(config):
    return (
        "# Cached DEVELOPMENT quality diagnosis; no feature discovery.\n"
        + "".join(
            f"[{section}]\n"
            + "".join(
                key + " = " + source_module.toml_value(value) + "\n"
                for key, value in values.items()
            )
            + "\n"
            for section, values in config.items()
        )
    ).encode()


def verified_source(root, plan, state):
    """Actual FULL136 + exact completed prerequisite; no partial source fallback."""
    root = Path(root).resolve()
    matches = [entry for entry in plan["jobs"] if entry["id"] == preflight.SOURCE_JOB]
    prior = state.get("jobs", {}).get(preflight.SOURCE_JOB, {})
    if (
        len(matches) != 1
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(matches[0])
        or prior.get("config") != matches[0]["config"]
    ):
        raise ValueError("Exact_FULL136_completed_source_prerequisite_required")
    run = run_directory(root, prior.get("run_dir"))
    if (
        not run.is_relative_to(root / "results/runs")
        or (run / "config.toml").read_bytes() != (root / matches[0]["config"]).read_bytes()
    ):
        raise ValueError("Exact_submitted_source_config_or_directory_mismatch")
    proof = source_module.audit_run(run, root=root)
    validate_model_proof(proof["model_proof"])
    values = {
        name: json.loads((run / "artifacts" / name).read_bytes())
        for name in (
            "case_metadata.json",
            "baselines.json",
            "cohort.json",
            "runtime.json",
        )
    }
    off = [row for row in values["baselines.json"] if row["enable_thinking"] is False]
    states_raw = (run / "artifacts/off_prefill_states.pt").read_bytes()
    if (
        len(off) != 68
        or proof["off_states_sha256"] != preflight.digest(states_raw)
        or len(values["case_metadata.json"]) != 68
    ):
        raise ValueError("Full_source_68_OFF_cached_inventory_required")
    asset = {
        "schema_version": 1,
        "evaluation_role": preflight.ROLE,
        "source_job_id": preflight.SOURCE_JOB,
        "source_system_prompt": behavior.MAIN_SYSTEM,
        "layers": list(preflight.LAYERS),
        "cases": values["case_metadata.json"],
        "cached_baselines": off,
        "source_cohort": values["cohort.json"],
        "source_model_proof": proof["model_proof"],
        "source_runtime": values["runtime.json"],
        "anchor_sha256": preflight.digest(states_raw),
        "n_cases": 68,
        "feature_selection_allowed": False,
        "automatic_reuse_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_validation": False,
        "source_provenance": {
            "source_run_directory": run.relative_to(root).as_posix(),
            "source_job_fingerprint": prior["fingerprint"],
            "source_config_sha256": preflight.digest((run / "config.toml").read_bytes()),
            "source_archive_sha256": proof["archive_sha256"],
            "source_submitted_archive_sha256": proof["source_zip_sha256"],
            "source_collection_receipt_sha256": preflight.digest(
                (run / "collection_receipt.json").read_bytes()
            ),
            "source_file_sha256": proof["file_sha256"],
        },
        "interpretation_limit": preflight.LIMITATION,
    }
    return asset, states_raw


def config_recipe(root, asset_raw, anchor_raw, layer):
    name = preflight.name_for_layer(layer)
    return {
        "run": {"name": name, "job": preflight.JOB},
        "model": {
            "id": behavior.MODEL,
            "revision": behavior.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "block_path_template": original.BLOCK_PATH,
        },
        "sae": {
            "repo_id": original.SAE_REPO,
            "revision": original.SAE_REVISION,
            "training_model_id": original.TRAINING_MODEL,
            "layer": layer,
            "d_model": 4096,
            "d_sae": 65536,
            "top_k": 50,
            "dtype": "float32",
            "device": "cpu",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "max_new_tokens": 64,
            "system_prompt": behavior.MAIN_SYSTEM,
            "enable_thinking": False,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": ASSET_PATH,
            "anchor_path": ANCHOR_PATH,
            "anchor_sha256": preflight.digest(anchor_raw),
            "token_site": "last",
            "evaluation_role": preflight.ROLE,
        },
        "diagnostic": {
            "feature_selection_allowed": False,
            "automatic_reuse_allowed": False,
            "causal_interpretation_allowed": False,
            "independent_validation": False,
            "reconstruction_is_feature_ablation": False,
            "numerical_quality_threshold_predeclared": False,
            "max_full_sae_layers_in_memory": 1,
        },
        "audit": {
            "metric_rtol": preflight.METRIC_RTOL,
            "metric_atol": preflight.METRIC_ATOL,
            "decoder_recompute_rtol": preflight.DECODER_RECOMPUTE_RTOL,
            "decoder_recompute_atol": preflight.DECODER_RECOMPUTE_ATOL,
        },
        "provenance": {
            "cohort_path": ASSET_PATH,
            "cohort_sha256": preflight.digest(asset_raw),
            "model_revision": behavior.REVISION,
            "model_config_sha256": behavior.CONFIG_SHA,
            "job_source_sha256": preflight.digest((root / JOB_PATH).read_bytes()),
            "preflight_helper_sha256": preflight.digest((root / HELPER_PATH).read_bytes()),
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def build_inputs(root, plan, state):
    """Pure proposal. Requires actual verified source; all four layers are included."""
    root = Path(root).resolve()
    asset, anchor = verified_source(root, plan, state)
    raw = encoded(asset)
    files, additions = {ASSET_PATH: raw, ANCHOR_PATH: anchor}, []
    for layer in preflight.LAYERS:
        name = preflight.name_for_layer(layer)
        path = f"experiments/configs/{name}.toml"
        config = config_recipe(root, raw, anchor, layer)
        files[path] = toml_bytes(config)
        if not behavior.typed_equal(tomllib.loads(files[path].decode()), config):
            raise ValueError("Cached_preflight_TOML_roundtrip_mismatch")
        entry = job(
            name,
            path,
            "One fixed layer: 68 real identity +68 signed reconstruction; "
            "cached OFF68 reused, no feature/trust claim.",
            timeout=1800,
            dependencies=[preflight.SOURCE_JOB],
        )
        entry.update(
            max_attempts=1,
            min_remaining_seconds=600,
            evaluation_role=preflight.ROLE,
            expected_total_cases=68,
            expected_baseline_responses=68,
            expected_cached_baseline_responses=68,
            expected_generated_baseline_responses=0,
            expected_identity_responses=68,
            expected_reconstruction_responses=68,
            expected_intervention_responses=136,
            expected_total_generated_responses=136,
            prespecified_layer=layer,
            feature_selection_allowed=False,
            automatic_reuse_allowed=False,
            causal_interpretation_allowed=False,
            analysis=[
                {
                    "argv": [
                        "{python}",
                        "scripts/append_greedy_cached_type_preflight_20261006.py",
                        option,
                        "{run_dir}",
                    ],
                    "timeout_seconds": 180,
                }
                for option in ("--audit-run", "--analyze-run")
            ],
        )
        additions.append(entry)
    for relative, proposed in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != proposed:
            raise ValueError("Changed_existing_cached_preflight_input")
    return files, additions


def prepare(queue_path, state_path, *, root=ROOT, apply=False):
    root, queue_path, state_path = Path(root).resolve(), Path(queue_path), Path(state_path)
    before = queue_path.read_bytes()
    plan, source_state = json.loads(before), json.loads(state_path.read_bytes())
    files, additions = build_inputs(root, plan, source_state)
    proposed = append_only(plan, additions)
    if apply:
        validate_completed_sources_unchanged(
            source_state, json.loads(state_path.read_bytes()), additions
        )
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_during_cached_preflight_proposal")
        for relative, raw in files.items():
            target = root / relative
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("Changed_frozen_cached_preflight_input")
        for relative, raw in files.items():
            target = root / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(raw)
        for entry in additions:
            validate_provenance_assets(tomllib.loads(files[entry["config"]].decode()), root)
        validate_plan(proposed, root)
        verified_source(root, plan, json.loads(state_path.read_bytes()))
        validate_completed_sources_unchanged(
            source_state, json.loads(state_path.read_bytes()), additions
        )
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_before_cached_preflight_append")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "interpretation_limit": preflight.LIMITATION,
    }


def numeric_equal(actual, expected):
    """Only recomputed floating metrics get roundoff tolerance, not labels/hash/dtypes."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and set(actual) == set(expected)
            and all(numeric_equal(actual[k], value) for k, value in expected.items())
        )
    if type(expected) is float:
        return (
            type(actual) is float
            and math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(
                actual, expected, rel_tol=preflight.METRIC_RTOL, abs_tol=preflight.METRIC_ATOL
            )
        )
    return behavior.typed_equal(actual, expected)


def validate_response(row, case, baseline, layer):
    for key in (
        "case_id",
        "prompt",
        "question",
        "correct_answer",
        "lure_answer",
        "primary_type",
        "condition",
        "semantic_group",
        "split",
        "pair_id",
    ):
        if not behavior.typed_equal(row.get(key), case[key]):
            raise ValueError("Actual_case_prompt_gold_or_type_changed")
    ids, generated, eos = (
        row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
    )
    if (
        not all(source_module.integers(v) for v in (ids, generated, eos))
        or ids != baseline["prompt_token_ids"]
        or len(generated) > 64
        or len(set(eos)) != len(eos)
        or any(t in eos for t in generated[:-1])
        or row.get("enable_thinking") is not False
        or type(row.get("seed")) is not int
        or row["seed"] != 42
        or row.get("model_id") != behavior.MODEL
        or not behavior.typed_equal(row.get("effective_generation_policy"), behavior.policy(False))
        or row.get("use_cache") is not True
        or row.get("generation_reused_noop") is not False
        or type(row.get("layer")) is not int
        or row["layer"] != layer
        or row.get("evaluation_role") != preflight.ROLE
        or type(row.get("prefill_patch_count")) is not int
        or row["prefill_patch_count"] != 1
        or type(row.get("applied_prefill_count")) is not int
        or row["applied_prefill_count"] != 1
    ):
        raise ValueError("Actual_token_generation_or_prefill_policy_changed")
    ended = generated[-1] in eos
    truncated = len(generated) >= 64 and not ended
    raw = row.get("raw_text")
    elapsed = row.get("elapsed_seconds")
    if (
        not isinstance(raw, str)
        or row.get("decoded_generated_text") != raw
        or type(elapsed) not in (float, int)
        or not math.isfinite(elapsed)
        or elapsed < 0
        or type(row.get("reasoning_tokens")) is not int
        or row["reasoning_tokens"] != 0
        or row.get("ended_with_eos") is not ended
        or row.get("hit_max_tokens") is not truncated
    ):
        raise ValueError("Actual_raw_EOS_or_timing_mismatch")
    thinking, answer = split_qwen_thinking(raw)
    lure = LureCase(
        case_id=case["case_id"],
        family=case["primary_type"],
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=behavior.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=False,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=thinking,
        answer=answer,
        answer_label=classify_lure_answer(answer, lure),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=elapsed,
        seed=42,
        hit_max_tokens=truncated,
        reasoning_tokens=0,
    )
    scored = json.loads(json.dumps(numeric_behavior_row(response)))
    if any(not behavior.typed_equal(row.get(key), value) for key, value in scored.items()):
        raise ValueError("Strict_numeric_protocol_or_truncation_rescore_mismatch")


def audit_run(run_dir, *, root=ROOT):
    """FULL archive + actual input/pre/post tensors + every 136 typed/rescored row."""
    run, root = Path(run_dir).resolve(), Path(root).resolve()
    values, hashes, receipt = verified_files(run, REQUIRED)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    asset = values["frozen_source.json"]
    layer = config["sae"]["layer"]
    name = preflight.name_for_layer(layer)
    manifest = values["artifact_manifest.json"]
    if (
        "DONE cached SAE quality preflight: 136 actual generations; 68 cached"
        not in (run / "artifacts/job.log").read_text(encoding="utf-8").splitlines()
    ):
        raise ValueError("Exact_remote_job_DONE_marker_required")
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != preflight.JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
        or not behavior.typed_equal(config, values["config_snapshot.json"])
    ):
        raise ValueError("Remote_run_or_config_identity_mismatch")
    launcher = json.loads((run / "launcher_manifest.json").read_bytes())["payload"]
    if (
        launcher.get("run_name") != name
        or launcher.get("job") != preflight.JOB
        or launcher.get("source") != "archive"
        or launcher.get("remote_output_root") != "/content/mindscopex_artifacts"
    ):
        raise ValueError("Launcher_identity_mismatch")
    tensor_values, tensor_hashes = {}, {}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for filename in TENSORS:
            raw = archive.read(filename)
            tensor_hashes[filename] = preflight.digest(raw)
            tensor_values[filename] = torch.load(
                run / "artifacts" / filename, map_location="cpu", weights_only=True
            )
    with zipfile.ZipFile(run / "source.zip") as source:
        if source.testzip() is not None or len(source.namelist()) != len(set(source.namelist())):
            raise ValueError("Submitted_source_archive_invalid")
        cfgpath = f"experiments/configs/{name}.toml"
        if (
            source.read(cfgpath) != (run / "config.toml").read_bytes()
            or json.loads(source.read(ASSET_PATH)) != asset
            or preflight.digest(source.read(ANCHOR_PATH)) != asset["anchor_sha256"]
            or preflight.digest(source.read(JOB_PATH)) != config["provenance"]["job_source_sha256"]
            or preflight.digest(source.read(HELPER_PATH))
            != config["provenance"]["preflight_helper_sha256"]
        ):
            raise ValueError("Submitted_source_assets_or_helper_changed")
        archived_asset = source.read(ASSET_PATH)
        archived_anchor = source.read(ANCHOR_PATH)
    if config["provenance"]["cohort_sha256"] != preflight.digest(archived_asset) or config["probe"][
        "anchor_sha256"
    ] != preflight.digest(archived_anchor):
        raise ValueError("Submitted_frozen_asset_SHA_mismatch")
    source_run = (root / asset["source_provenance"]["source_run_directory"]).resolve()
    if not source_run.is_relative_to(root / "results/runs") or not source_run.name.endswith(
        "_" + preflight.SOURCE_JOB
    ):
        raise ValueError("Immutable_source_run_identity_mismatch")
    source_proof = source_module.audit_run(source_run, root=root)
    for key, actual in {
        "source_archive_sha256": source_proof["archive_sha256"],
        "source_submitted_archive_sha256": source_proof["source_zip_sha256"],
        "source_collection_receipt_sha256": preflight.digest(
            (source_run / "collection_receipt.json").read_bytes()
        ),
        "source_config_sha256": preflight.digest((source_run / "config.toml").read_bytes()),
        "source_file_sha256": source_proof["file_sha256"],
    }.items():
        if asset["source_provenance"].get(key) != actual:
            raise ValueError("Immutable_source_receipts_changed")
    if not behavior.typed_equal(asset["source_model_proof"], source_proof["model_proof"]):
        raise ValueError("Immutable_source_model_proof_changed")
    source_state = torch.load(
        source_run / "artifacts/off_prefill_states.pt", map_location="cpu", weights_only=True
    )
    source_cases = json.loads((source_run / "artifacts/case_metadata.json").read_bytes())
    source_rows = json.loads((source_run / "artifacts/baselines.json").read_bytes())
    if (
        not behavior.typed_equal(asset["cases"], source_cases)
        or not behavior.typed_equal(
            asset["cached_baselines"], [r for r in source_rows if r["enable_thinking"] is False]
        )
        or not behavior.typed_equal(values["baselines.json"], asset["cached_baselines"])
    ):
        raise ValueError("Exact_cached_source_rows_or_cases_changed")
    preflight.validate_inputs(config, asset, tensor_values["cached_states.pt"])
    for cid, own in source_state.items():
        for source_layer, vector in own.items():
            if not preflight.same_tensor(
                vector, tensor_values["cached_states.pt"][cid][source_layer]
            ):
                raise ValueError("Exact_source_cached_tensor_bytes_changed")
    expected_config = config_recipe(root, archived_asset, archived_anchor, layer)
    # Compare frozen helper/job pins to submitted bytes, not future unrelated source edits.
    for key in ("job_source_sha256", "preflight_helper_sha256"):
        expected_config["provenance"][key] = config["provenance"][key]
    if not behavior.typed_equal(config, expected_config):
        raise ValueError("Fixed_preflight_recipe_changed")
    proof = values["model_proof.json"]
    validate_model_proof(proof)
    for key in (
        "revision",
        "config_sha256",
        "source_package_proof",
        "weight_manifest",
        "head_dtype",
        "head_shape",
        "attn_implementation_actual",
    ):
        if not behavior.typed_equal(proof[key], asset["source_model_proof"][key]):
            raise ValueError("Source_target_verified_model_drift")
    runtime = values["runtime.json"]
    for key, expected in {
        "actual_prefill_inside_generate": True,
        "additional_standalone_forward": False,
        "state_dtype": "torch.bfloat16",
        "head_dtype": "torch.bfloat16",
        "block_path": original.BLOCK_PATH,
        "decoder_bias_included": True,
        "sae_reconstruction_error_retained": False,
        "signed_topk_no_relu": True,
    }.items():
        if not behavior.typed_equal(runtime.get(key), expected):
            raise ValueError("Actual_runtime_prefill_precision_or_reconstruction_semantics_changed")
    if (
        runtime.get("model_proof") != proof
        or type(runtime.get("layer")) is not int
        or runtime["layer"] != layer
        or runtime.get("cached_baselines") != 68
        or type(runtime.get("cached_baselines")) is not int
        or type(runtime.get("generated_baselines")) is not int
        or runtime["generated_baselines"] != 0
        or runtime.get("single_full_sae_dictionary_in_memory") is not True
        or runtime.get("job_source_sha256") != config["provenance"]["job_source_sha256"]
        or not behavior.typed_equal(runtime.get("policy"), behavior.policy(False))
    ):
        raise ValueError("Actual_runtime_model_or_generation_mismatch")
    sae = values["sae_provenance.json"]
    required_sae = {
        "repo_id": original.SAE_REPO,
        "revision": original.SAE_REVISION,
        "config_sha256": original.SAE_CONFIG_SHA256,
        "layer": layer,
        "file_sha256": original.SAE_FILE_SHA256[layer],
        "file_size_bytes": original.SAE_FILE_BYTES,
        "d_model": 4096,
        "d_sae": 65536,
        "top_k": 50,
        "hook_point": "resid_post",
        "dtype": "torch.float32",
        "device": "cpu",
        "training_model_id": original.TRAINING_MODEL,
        "training_model_revision_known": False,
        "filename": f"layer{layer}.sae.pt",
    }
    if any(not behavior.typed_equal(sae.get(key), value) for key, value in required_sae.items()):
        raise ValueError("Pinned_layer_SAE_provenance_mismatch")
    tensor_digests = sae.get("tensor_sha256")
    if (
        not isinstance(tensor_digests, dict)
        or set(tensor_digests) != {"W_enc", "W_dec", "b_enc", "b_dec"}
        or any(
            not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
            for value in tensor_digests.values()
        )
    ):
        raise ValueError("Pinned_SAE_tensor_hash_receipt_required")
    metrics, sparse = (
        values["reconstruction_metrics.json"],
        values["retained_topk_activations.json"],
    )
    cases = {c["case_id"]: c for c in asset["cases"]}
    baselines = {r["case_id"]: r for r in asset["cached_baselines"]}
    if (
        len(metrics) != 68
        or {r["case_id"] for r in metrics} != set(cases)
        or set(sparse) != set(cases)
    ):
        raise ValueError("All_68_reconstruction_metrics_required")
    fp32, bf16, decoder = (
        tensor_values[k]
        for k in (
            "reconstruction_states_fp32.pt",
            "replacement_states_bf16.pt",
            "retained_decoder.pt",
        )
    )
    if (
        set(fp32) != set(cases)
        or set(bf16) != set(cases)
        or set(decoder.get("columns", {})) != set(cases)
    ):
        raise ValueError("All_reconstruction_tensor_keys_required")
    for metric in metrics:
        cid = metric["case_id"]
        x, y, z = source_state[cid][layer], fp32[cid], bf16[cid]
        own = sparse[cid]
        if (
            not preflight.state_ok(y, dtype=torch.float32)
            or not preflight.state_ok(z)
            or not preflight.same_tensor(y.to(torch.bfloat16), z)
            or not source_module.integers(own.get("indices"))
            or len(own["indices"]) != len(set(own["indices"]))
            or len(own["indices"]) != 50
            or any(index >= 65536 for index in own["indices"])
            or not isinstance(own.get("values"), list)
            or len(own["values"]) != 50
            or any(
                type(value) not in (float, int) or not math.isfinite(value)
                for value in own["values"]
            )
        ):
            raise ValueError("Signed_TopK_or_realized_reconstruction_mismatch")
        vals = torch.tensor(own["values"], dtype=torch.float32)
        expected_ties = preflight.retained_ties(own["indices"], own["values"])
        if any(
            not behavior.typed_equal(own.get(key), value) for key, value in expected_ties.items()
        ):
            raise ValueError("Actual_retained_TopK_tie_metadata_mismatch")
        col, bias = decoder["columns"][cid], decoder["bias"]
        if (
            not torch.is_tensor(col)
            or col.dtype != torch.float32
            or col.shape != (4096, 50)
            or not bool(torch.isfinite(col).all())
            or not preflight.state_ok(bias, dtype=torch.float32)
            or not torch.allclose(
                col @ vals + bias,
                y,
                rtol=preflight.DECODER_RECOMPUTE_RTOL,
                atol=preflight.DECODER_RECOMPUTE_ATOL,
            )
        ):
            raise ValueError("Retained_decoder_signed_sum_or_bias_recompute_mismatch")
        expected_metric = {
            "case_id": cid,
            "layer": layer,
            **original.reconstruction_metrics(x, y),
            **original.activation_metrics(vals),
            "realized_bf16": original.reconstruction_metrics(x, z),
            "original_state_sha256": original.tensor_sha256(x),
            "requested_fp32_reconstruction_sha256": original.tensor_sha256(y),
            "realized_bf16_replacement_sha256": original.tensor_sha256(z),
            "decoder_bias_included": True,
            "sae_error_retained": False,
        }
        if not numeric_equal(metric, expected_metric):
            raise ValueError("Reconstruction_or_signed_activation_metrics_changed")
    bank = tensor_values["decoder_bank.pt"]
    union = sorted({feature for own in sparse.values() for feature in own["indices"]})
    if not isinstance(bank, dict) or set(bank) != {
        "feature_ids",
        "decoder_vectors",
        "decoder_norms",
    }:
        raise ValueError("Decoder_export_tensor_inventory_mismatch")
    ids, vectors, norms = (bank[key] for key in ("feature_ids", "decoder_vectors", "decoder_norms"))
    if (
        not torch.is_tensor(ids)
        or ids.dtype != torch.long
        or ids.device.type != "cpu"
        or tuple(ids.shape) != (len(union),)
        or ids.tolist() != union
        or len(union) > 68 * 50
        or not torch.is_tensor(vectors)
        or vectors.dtype != torch.float32
        or vectors.device.type != "cpu"
        or tuple(vectors.shape) != (4096, len(union))
        or not bool(torch.isfinite(vectors).all())
        or not preflight.state_ok(norms, width=65536, dtype=torch.float32)
        or bool((norms < 0).any())
        or not torch.allclose(
            norms.index_select(0, ids),
            vectors.norm(dim=0),
            rtol=preflight.DECODER_RECOMPUTE_RTOL,
            atol=preflight.DECODER_RECOMPUTE_ATOL,
        )
    ):
        raise ValueError("Decoder_export_ID_orientation_norm_or_finite_mismatch")
    lookup = {feature: index for index, feature in enumerate(union)}
    for cid, own in sparse.items():
        columns = vectors.index_select(
            1, torch.tensor([lookup[feature] for feature in own["indices"]], dtype=torch.long)
        )
        if not preflight.same_tensor(columns, decoder["columns"][cid]):
            raise ValueError("Exported_decoder_columns_differ_from_actual_retained_columns")
    expected_export = preflight.export_receipt(bank, sae, n_cases=68, d_model=4096, d_sae=65536)
    if not behavior.typed_equal(values["decoder_export.json"], expected_export):
        raise ValueError("Decoder_export_source_hash_or_tensor_receipt_mismatch")
    rows = values["responses.json"]
    keys = [(r.get("case_id"), r.get("arm")) for r in rows]
    expected = {(cid, arm) for cid in cases for arm in preflight.ARMS}
    if len(rows) != 136 or len(set(keys)) != 136 or set(keys) != expected:
        raise ValueError("Full_136_actual_arm_matrix_required")
    if (
        type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 68
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 136
    ):
        raise ValueError("Full_cached_vs_generated_receipt_counts_mismatch")
    pre, post = tensor_values["captured_states.pt"], tensor_values["applied_states.pt"]
    expected_keys = {cid + "::" + arm for cid, arm in expected}
    if set(pre) != expected_keys or set(post) != expected_keys:
        raise ValueError("All_actual_pre_and_post_state_tensors_required")
    checks = []
    for row in rows:
        cid, arm = row["case_id"], row["arm"]
        validate_response(row, cases[cid], baselines[cid], layer)
        key = cid + "::" + arm
        h0, after = pre[key], post[key]
        replacement = source_state[cid][layer] if arm == "identity" else bf16[cid]
        if (
            not preflight.state_ok(h0)
            or not preflight.state_ok(after)
            or row.get("actual_prefill_state_sha256") != original.tensor_sha256(h0)
            or row.get("actual_applied_state_sha256") != original.tensor_sha256(after)
            or row.get("replacement_state_sha256") != original.tensor_sha256(replacement)
            or type(row.get("edit_l2")) is not float
            or not math.isclose(
                row["edit_l2"],
                float((after.float() - h0.float()).norm()),
                rel_tol=1e-7,
                abs_tol=1e-9,
            )
        ):
            raise ValueError("Actual_post_tensor_hash_or_physical_edit_changed")
        checks.append(
            {
                "case_id": cid,
                "layer": layer,
                "arm": arm,
                **preflight.comparisons(
                    baselines[cid], row, source_state[cid][layer], h0, after, replacement
                ),
            }
        )
    if not behavior.typed_equal(values["fidelity_checks.json"], checks):
        raise ValueError("Fidelity_boolean_must_match_actual_saved_tensors_and_outputs")
    progress = values["progress.json"]
    for key, expected_value in {
        "stage": "complete",
        "completed": 136,
        "total": 136,
        "complete": True,
        "failed": False,
        "n_cached_baselines": 68,
        "n_generated_baselines": 0,
        "n_responses": 136,
    }.items():
        if not behavior.typed_equal(progress.get(key), expected_value):
            raise ValueError("Full_typed_progress_denominator_required")
    summary = preflight.summarize(asset, rows, metrics, checks, layer=layer, complete=True)
    if not numeric_equal(values["summary.json"], summary):
        raise ValueError("Descriptive_quality_summary_recompute_mismatch")
    return {
        "technical_audit": "passed",
        "source_fidelity_gate": summary["source_fidelity_gate"],
        "scientific_sae_trust_established": False,
        "feature_selection_allowed": False,
        "automatic_reuse_allowed": False,
        "causal_interpretation_allowed": False,
        "run_name": name,
        "layer": layer,
        "cached_baselines": 68,
        "actual_generations": 136,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "tensor_sha256": tensor_hashes,
        "model_proof": proof,
        "sae_provenance": sae,
        "decoder_export": expected_export,
        "descriptive_summary": summary,
    }


def analyze_run(run_dir, *, root=ROOT):
    proof = audit_run(run_dir, root=root)
    summary = proof["descriptive_summary"]
    result = {
        **proof,
        "job": preflight.JOB,
        "evaluation_role": preflight.ROLE,
        "status": "completed_descriptive_cached_preflight",
        "summary": summary,
        "groups": summary["groups"],
        "counts": {
            "cases": 68,
            "baselines": 68,
            "cached_baselines": 68,
            "generated_baselines": 0,
            "responses": 136,
            "interventions": 136,
            "identity": 68,
            "reconstruction_only": 68,
            "total_generated_responses": 136,
        },
        "signals": {
            "preflight_passed_technical": int(summary["preflight_passed_technical"]),
            "feature_discovery_candidate_pairs": 0,
            "development_lure_rescue_case_arms": 0,
            "heldout_trap_lure_rescue_case_arms": 0,
        },
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--state", type=Path, default=ROOT / STATE_PATH)
    parser.add_argument("--apply", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run", type=Path)
    actions.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.apply and (args.audit_run or args.analyze_run):
        parser.error("--apply cannot accompany audit/analysis")
    result = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if args.analyze_run
        else prepare(args.queue, args.state, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

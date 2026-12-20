"""Propose a pinned 9B Base-SAE -> post-model descriptive preflight.

Default preparation is strictly read-only. Only --apply creates immutable new
inputs and appends one job. This does not rank features or authorize their reuse.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_layer_discovery_20261006 import (  # noqa: E402
    COHORT_PATH,
    COHORT_SHA256,
    QUEUE_PATH,
    frozen_cohort,
    render_toml,
)
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

NAME = "research_20261006_greedy_sae_9b_base_to_post_preflight"
MODEL = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_CONFIG_SHA256 = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50"
SAE_REVISION = "7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8"
SAE_CONFIG_SHA256 = "df3e69935ee4b9b0c496e27ff9f27571b1bbcb7657575d58c217f2915d786bf3"
TRAINING_MODEL = "Qwen/Qwen3.5-9B-Base"
LAYERS = (15, 23, 27, 31)
ROLE = "development_base_to_post_sae_domain_transfer_preflight"
CONFIG_PATH = f"experiments/configs/{NAME}.toml"
INVENTORY_PATH = f"experiments/assets/{NAME}_inventory.json"
LIMITATION = (
    "Base-trained SAE applied to a different, post-trained checkpoint: exploratory DEVELOPMENT "
    "domain-transfer preflight only. Complete whole-state reconstruction (including decoder bias) "
    "is a reconstruction-quality diagnostic, not a feature ablation or useful-steering result. "
    "Technical completion does not validate SAE semantics, causal mechanisms or universal "
    "features. No numerical quality acceptance threshold, candidate ranking or automatic "
    "discovery/reuse is authorized. The existing 27B feature IDs and banks are never used."
)
ARITHMETIC = (
    ("subtract_zero", "What is 7 minus 7?", "0", "50"),
    ("add_fifty", "What is 25 plus 25?", "50", "0"),
    ("add_two", "What is 1 plus 1?", "2", "3"),
    ("add_three", "What is 1 plus 2?", "3", "2"),
    ("add_seven", "What is 3 plus 4?", "7", "0"),
    ("multiply_twelve", "What is 3 times 4?", "12", "3"),
)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def typed_equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return set(first) == set(second) and all(
            typed_equal(first[key], second[key]) for key in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            typed_equal(a, b) for a, b in zip(first, second, strict=True))
    return first == second


def build_inputs(root=ROOT):
    """Pure proposal: frozen inventory and public revision pins, no outcomes/API."""
    root = Path(root).resolve()
    cohort = frozen_cohort(root)
    rows = []
    for pair in cohort["pairs"]:
        for condition in ("trap", "clean"):
            case = pair[condition]
            rows.append({
                "case_id": case["case_id"], "prompt": case["prompt"],
                "correct_answer": case["correct_answer"], "lure_answer": case["lure_answer"],
                "condition": condition, "semantic_group": pair["semantic_group"],
                "primary_type": pair["primary_type"], "source_split": pair["split"],
                "evaluation_role": ROLE, "known_development": True,
            })
    rows.extend({
        "case_id": "numeric_control_" + key, "prompt": prompt + "\nAnswer:",
        "correct_answer": correct, "lure_answer": foil,
        "condition": "numeric_control", "semantic_group": "numeric_control_" + key,
        "primary_type": "numeric_control", "source_split": "control",
        "evaluation_role": ROLE, "known_development": True,
        "designated_foil_is_cognitive_lure": False,
    } for key, prompt, correct, foil in ARITHMETIC)
    inventory = {
        "case_ids": [row["case_id"] for row in rows], "cases": rows,
        "cohort_path": COHORT_PATH, "cohort_sha256": COHORT_SHA256,
        "evaluation_role": ROLE, "n_cases": 66, "n_pairs": 30,
        "n_semantic_families_in_pairs": 28,
        "feature_selection_allowed": False, "causal_interpretation_allowed": False,
        "independent_validation": False, "automatic_reuse_allowed": False,
    }
    inventory_raw = encoded(inventory)
    provenance = {
        "cohort_path": COHORT_PATH, "cohort_sha256": COHORT_SHA256,
        "case_selection_path": INVENTORY_PATH, "case_selection_sha256": sha256(inventory_raw),
        "model_id": MODEL, "model_revision": MODEL_REVISION,
        "model_config_sha256": MODEL_CONFIG_SHA256, "sae_repo_id": SAE_REPO,
        "sae_revision": SAE_REVISION, "sae_config_sha256": SAE_CONFIG_SHA256,
        "sae_training_model_id": TRAINING_MODEL, "evaluation_role": ROLE,
        "sae_training_checkpoint_revision_known": False,
        "revision_metadata_checked_date": "2026-10-06",
        "model_revision_source": "https://huggingface.co/" + MODEL + "/tree/" + MODEL_REVISION,
        "sae_revision_source": "https://huggingface.co/" + SAE_REPO + "/tree/" + SAE_REVISION,
        "feature_selection_allowed": False, "causal_interpretation_allowed": False,
        "automatic_reuse_allowed": False, "independent_validation": False,
        "existing_27b_feature_ids_used": False, "interpretation_limit": LIMITATION,
        "sae_checkpoint_file_bytes": 2147764603,
        "sae_checkpoint_lfs_sha256_in_layer_order": [
            "cfcf588026d0a6f705c0698c0fff35cd60aab2ab8e30068a053a0d3f30870cf4",
            "e76df701b50e897b64d022be1223948b62baf7893ecdccc71e298303c4e8c2b4",
            "1704cc58e8457d01bcc8017dc0ada9e54705199e045905fa5604410cd1646fa1",
            "c0a76e3b4be583344525acbef6306784b26ecd085d73cc3349d86f7e0a3650a4",
        ],
    }
    config = {
        "run": {"name": NAME, "job": "sae_domain_transfer_preflight"},
        "model": {"id": MODEL, "revision": MODEL_REVISION, "dtype": "bfloat16",
                  "device_map": "auto", "attn_implementation": "sdpa",
                  "block_path_template": "model.language_model.layers.{layer}"},
        "sae": {"repo_id": SAE_REPO, "revision": SAE_REVISION,
                "training_model_id": TRAINING_MODEL, "layers": list(LAYERS),
                "d_model": 4096, "d_sae": 65536, "top_k": 50,
                "dtype": "float32", "device": "cpu"},
        "generation": {"do_sample": False, "num_beams": 1, "seeds": [42],
                       "max_new_tokens": 64, "system_prompt": SYSTEM,
                       "enable_thinking": False, "use_cache": True},
        "probe": {"cohort_path": COHORT_PATH, "case_selection_path": INVENTORY_PATH,
                  "include_numeric_controls": True, "token_site": "last",
                  "evaluation_role": ROLE},
        "diagnostic": {"feature_selection_allowed": False, "causal_interpretation_allowed": False,
                       "automatic_reuse_allowed": False, "independent_validation": False,
                       "reconstruction_is_feature_ablation": False,
                       "decoder_bias_included": True, "signed_topk_no_relu": True,
                       "numerical_quality_threshold_predeclared": False,
                       "scientific_trust_claim": False, "max_full_sae_layers_in_memory": 1,
                       "interpretation_limit": LIMITATION},
        "provenance": provenance,
        "colab": {"gpu": "G4"},
        "remote": {"source": "archive", "repo_dir": "/content/mindscopex_analysis",
                   "output_root": "/content/mindscopex_artifacts"},
    }
    toml_text = render_toml(config)
    toml_text = "# Pinned Base-to-post reconstruction preflight; no feature discovery.\n" + (
        toml_text.split("\n", 1)[1])
    files = {CONFIG_PATH: toml_text.encode("utf-8"), INVENTORY_PATH: inventory_raw}
    for relative, raw in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Changed existing preflight input: " + relative)
    entry = job(
        NAME, CONFIG_PATH,
        "Descriptive reconstruction/identity preflight for official9B Base SAE on post9B: "
        "all66 knownDEV cases at4 prespecified layers, signedTopK50 with decoder bias; "
        "no feature selection, causal claim or automatic SAE reuse.", timeout=5400,
    )
    entry.update(
        evaluation_role=ROLE, expected_total_cases=66, expected_baseline_responses=66,
        expected_identity_responses=264, expected_reconstruction_responses=264,
        expected_intervention_responses=528, expected_total_generated_responses=594,
        prespecified_layers=list(LAYERS), feature_selection_allowed=False,
        causal_interpretation_allowed=False, automatic_reuse_allowed=False,
        independent_validation=False, provenance=copy.deepcopy(provenance),
        analysis=[
            {"argv": ["{python}", "scripts/append_greedy_sae_domain_preflight_20261006.py",
                      "--audit-run", "{run_dir}"], "timeout_seconds": 180},
            {"argv": ["{python}", "scripts/append_greedy_sae_domain_preflight_20261006.py",
                      "--analyze-run", "{run_dir}"], "timeout_seconds": 180},
        ],
    )
    return files, [entry]


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root)
    proposed = append_only(plan, additions)
    if apply:
        # Validate all existing paths first; never replace a changed same-name input.
        for relative, raw in files.items():
            path = root / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Changed frozen preflight input")
        for relative, raw in files.items():
            path = root / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        frozen_cohort(root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during preflight proposal")
        atomic_json(queue_path, proposed)
    return {"applied": apply, "proposed_files": len(files), "new_jobs": additions,
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(proposed["jobs"]),
            "interpretation_limit": LIMITATION}


def audit_run(run_dir, *, root=ROOT):
    """Require the whole collection and every predeclared case/layer/arm."""
    import torch

    from experiments.jobs import sae_domain_transfer_preflight as preflight
    from experiments.jobs.free_generation_sae_falsification import (
        strict_numeric_label,
        strict_numeric_output,
    )
    from scripts.append_greedy_cat_norm_diagnostic_20261006 import verified_payloads

    run = Path(run_dir)
    required = (
        "config_snapshot.json", "summary.json", "progress.json", "runtime.json",
        "baselines.json", "responses.json", "cohort.json", "case_metadata.json",
        "reconstruction_metrics.json", "identity_audit.json", "sae_provenance.json",
        "prompt_token_ids.json", "retained_topk_activations.json", "artifact_manifest.json",
    )
    values, hashes, receipt = verified_payloads(run, required)
    manifest = values["artifact_manifest.json"]
    if (manifest.get("run_name") != NAME
            or manifest.get("job") != "sae_domain_transfer_preflight"
            or type(manifest.get("job_returncode")) is not int or manifest["job_returncode"] != 0
            or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + NAME):
        raise ValueError("Preflight_remote_manifest_identity_mismatch")
    manifest_names = [row.get("name") for row in manifest["files"]]
    if len(manifest_names) != len(set(manifest_names)):
        raise ValueError("Preflight_remote_manifest_duplicate_files")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    files, _ = build_inputs(root)
    if (not typed_equal(config, tomllib.loads(files[CONFIG_PATH].decode()))
            or not typed_equal(config, values["config_snapshot.json"])):
        raise ValueError("Preflight_submitted_protocol_changed")
    preflight.validate_config(config)
    launcher = json.loads((run / "launcher_manifest.json").read_bytes())
    payload = launcher.get("payload", {})
    if (payload.get("run_name") != NAME or payload.get("job") != "sae_domain_transfer_preflight"
            or payload.get("source") != "archive"
            or payload.get("remote_output_root") != "/content/mindscopex_artifacts"):
        raise ValueError("Preflight_launcher_identity_mismatch")
    source_archive_bytes = (run / "source.zip").read_bytes()
    with zipfile.ZipFile(run / "source.zip") as source_archive:
        if (source_archive.testzip() is not None
                or len(source_archive.namelist()) != len(set(source_archive.namelist()))
                or source_archive.read(COHORT_PATH) != (Path(root) / COHORT_PATH).read_bytes()
                or source_archive.read(INVENTORY_PATH) != files[INVENTORY_PATH]):
            raise ValueError("Preflight_submitted_source_or_inventory_mismatch")
        archived_job_sha = sha256(source_archive.read(
            "experiments/jobs/sae_domain_transfer_preflight.py"))
    inventory = json.loads(files[INVENTORY_PATH])
    cases = {row["case_id"]: row for row in inventory["cases"]}
    metadata = values["case_metadata.json"]
    if set(metadata) != set(cases) or any(
        metadata[case_id].get("semantic_group") != case["semantic_group"]
        or metadata[case_id].get("target_type") != case["primary_type"]
        or metadata[case_id].get("condition") != case["condition"]
        or metadata[case_id].get("evaluation_role") != ROLE
        for case_id, case in cases.items()
    ):
        raise ValueError("Preflight_frozen_case_metadata_mismatch")
    baselines, rows, metrics = (values[key] for key in (
        "baselines.json", "responses.json", "reconstruction_metrics.json"))
    if (len(baselines) != 66 or len(rows) != 528 or len(metrics) != 264
            or receipt.get("baseline_rows") != 66 or receipt.get("intervention_rows") != 528
            or values["cohort.json"] != frozen_cohort(root)):
        raise ValueError("Preflight_matrix_or_frozen_cohort_mismatch")
    baseline_by_case = {row["case_id"]: row for row in baselines}
    if set(baseline_by_case) != set(cases) or len(baseline_by_case) != len(baselines):
        raise ValueError("Preflight_baseline_case_set_mismatch")
    keys = []
    for index, row in enumerate([*baselines, *rows]):
        case = cases.get(row.get("case_id"))
        if (not case or row.get("model_id") != MODEL or type(row.get("seed")) is not int
                or row["seed"] != 42 or row.get("enable_thinking") is not False
                or row.get("prompt") != case["prompt"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or row.get("use_cache") is not True
                or not isinstance(row.get("generated_token_ids"), list)
                or any(type(token) is not int for token in row["generated_token_ids"])
                or row.get("prompt_token_ids") != values["prompt_token_ids.json"][row["case_id"]]
                or not isinstance(row.get("valid_complete_answer"), bool)
                or not isinstance(row.get("hit_max_tokens"), bool)
                or row.get("evaluation_role") != ROLE
                or row.get("causal_interpretation_allowed") is not False
                or row.get("feature_selection_allowed") is not False
                or row.get("semantic_group") != case["semantic_group"]
                or row.get("target_type") != case["primary_type"]
                or row.get("condition") != case["condition"]
                or not typed_equal(row.get("effective_generation_policy"),
                                   preflight.fixed_generation_policy())
                or type(row.get("input_tokens")) is not int
                or row["input_tokens"] != len(row["prompt_token_ids"])
                or type(row.get("output_tokens")) is not int
                or row["output_tokens"] != len(row["generated_token_ids"])):
            raise ValueError("Preflight_response_provenance_or_protocol_mismatch")
        eos = row.get("eos_token_ids")
        if (not isinstance(eos, list) or any(type(token) is not int for token in eos)
                or type(row.get("ended_with_eos")) is not bool
                or row.get("ended_with_eos") != bool(
                    row["generated_token_ids"] and row["generated_token_ids"][-1] in eos)):
            raise ValueError("Preflight_terminal_ID_mismatch")
        truncated = row["output_tokens"] >= 64 and not row["ended_with_eos"]
        valid_complete = not truncated and strict_numeric_output(row["raw_text"])
        label = ("truncated" if truncated else "invalid" if not valid_complete else
                 strict_numeric_label(row["raw_text"], case["correct_answer"], case["lure_answer"]))
        if (row["hit_max_tokens"] != truncated or row["valid_complete_answer"] != valid_complete
                or row["answer_label"] != label):
            raise ValueError("Preflight_strict_numeric_or_truncation_recompute_mismatch")
        if index >= len(baselines):
            if type(row.get("layer")) is not int:
                raise ValueError("Preflight_layer_coordinates_must_be_integers")
            keys.append((row["case_id"], row.get("layer"), row.get("arm")))
            if (row.get("generation_reused_noop") is not False
                    or type(row.get("prefill_patch_count")) is not int
                    or row["prefill_patch_count"] != 1):
                raise ValueError("Preflight_actual_generation_or_hook_count_mismatch")
    expected = {(case_id, layer, arm) for case_id in cases for layer in LAYERS
                for arm in ("identity", "reconstruction_only")}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Preflight_full_case_layer_arm_matrix_missing")
    tensor_files = ("states.pt", "reconstruction_states_fp32.pt", "replacement_states_bf16.pt")
    tensors, tensor_hashes = {}, {}
    remote = {row["name"]: row for row in values["artifact_manifest.json"]["files"]}
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        if (len(archive.namelist()) != len(set(archive.namelist()))
                or set(archive.namelist()) - {"artifact_manifest.json"} != set(manifest_names)):
            raise ValueError("Preflight_full_remote_manifest_file_set_mismatch")
        for name in tensor_files:
            raw = (run / "artifacts" / name).read_bytes()
            if (archive.read(name) != raw or remote.get(name, {}).get("sha256") != sha256(raw)
                    or remote[name].get("size") != len(raw)):
                raise ValueError("Preflight_tensor_file_remote_SHA_mismatch")
            tensors[name] = torch.load(
                run / "artifacts" / name, map_location="cpu", weights_only=True)
            tensor_hashes[name] = sha256(raw)
    for filename, states in tensors.items():
        dtype = torch.float32 if filename == "reconstruction_states_fp32.pt" else torch.bfloat16
        if set(states) != set(LAYERS) or any(type(layer) is not int for layer in states):
            raise ValueError("Preflight_saved_layers_missing")
        for layer, case_states in states.items():
            if set(case_states) != set(cases) or any(
                not isinstance(vector, torch.Tensor) or vector.dtype != dtype
                or tuple(vector.shape) != (4096,) or not bool(torch.isfinite(vector).all())
                for vector in case_states.values()
            ):
                raise ValueError("Preflight_saved_state_shape_dtype_finite_mismatch")
    metric_keys, recomputed_checks = [], []
    for metric in metrics:
        case_id, layer = metric["case_id"], metric["layer"]
        if type(layer) is not int or layer not in LAYERS or case_id not in cases:
            raise ValueError("Preflight_metric_coordinate_mismatch")
        if (metric.get("semantic_group") != cases[case_id]["semantic_group"]
                or metric.get("target_type") != cases[case_id]["primary_type"]
                or metric.get("condition") != cases[case_id]["condition"]):
            raise ValueError("Preflight_metric_frozen_type_metadata_mismatch")
        metric_keys.append((case_id, layer))
        x, y, realized = (tensors[name][layer][case_id] for name in tensor_files)
        if not torch.equal(y.to(torch.bfloat16), realized):
            raise ValueError("Preflight_reconstruction_BF16_cast_mismatch")
        actual = preflight.reconstruction_metrics(x, y)
        actual_activation = preflight.activation_metrics(torch.tensor(
            values["retained_topk_activations.json"][str(layer)][case_id]["values"],
            dtype=torch.float32))
        for key, value in {**actual, **actual_activation}.items():
            if not typed_equal(metric.get(key), value):
                raise ValueError("Preflight_reconstruction_metric_recompute_mismatch")
        if (metric["realized_bf16"] != preflight.reconstruction_metrics(x, realized)
                or metric["original_state_sha256"] != preflight.tensor_sha256(x)
                or metric["requested_fp32_reconstruction_sha256"] != preflight.tensor_sha256(y)
                or metric["realized_bf16_replacement_sha256"] != preflight.tensor_sha256(realized)):
            raise ValueError("Preflight_saved_state_and_metric_hash_mismatch")
        retained = values["retained_topk_activations.json"][str(layer)][case_id]
        if (len(retained["indices"]) != 50 or len(set(retained["indices"])) != 50
                or any(type(fid) is not int or not 0 <= fid < 65536 for fid in retained["indices"])
                or len(retained["values"]) != 50 or metric.get("decoder_bias_included") is not True
                or metric.get("sae_error_retained") is not False):
            raise ValueError("Preflight_retained_TopK_or_reconstruction_semantics_mismatch")
    if (len(metric_keys) != len(set(metric_keys))
            or set(metric_keys) != {(case_id, layer) for case_id in cases for layer in LAYERS}):
        raise ValueError("Preflight_complete_metrics_missing")
    for row in rows:
        case_id, layer, arm = row["case_id"], row["layer"], row["arm"]
        state = tensors["states.pt"][layer][case_id]
        replacement = (state if arm == "identity"
                       else tensors["replacement_states_bf16.pt"][layer][case_id])
        if (row["replacement_state_sha256"] != preflight.tensor_sha256(replacement)
                or row["actual_prefill_state_sha256"] != preflight.tensor_sha256(state)
                or row.get("edit_l2") != float((replacement.float() - state.float()).norm())):
            raise ValueError("Preflight_actual_replacement_hash_mismatch")
        if arm == "identity":
            check = {"case_id": case_id, "layer": layer,
                     **preflight.exact_identity(baseline_by_case[case_id], row, state, state,
                                               baseline_by_case[case_id]["prompt_token_ids"])}
            check["original_prefill_state_exact"] = (
                row["actual_prefill_state_sha256"] == preflight.tensor_sha256(state))
            recomputed_checks.append(check)
    recorded_identity = values["identity_audit.json"]
    if (recorded_identity.get("checks") != recomputed_checks
            or type(recorded_identity.get("n")) is not int or recorded_identity["n"] != 264
            or type(recorded_identity.get("mismatches")) is not int
            or recorded_identity["mismatches"] != 0
            or recorded_identity.get("all_cases_all_layers") is not True
            or any(not all(check[field] for field in (
                "raw_output_exact", "generated_token_ids_exact", "prompt_token_ids_exact",
                "original_prefill_state_exact")) for check in recomputed_checks)):
        raise ValueError("Preflight_identity_exact_check_failed")
    progress = values["progress.json"]
    if (progress.get("complete") is not True
            or type(progress.get("completed")) is not int or progress["completed"] != 594
            or type(progress.get("total")) is not int or progress["total"] != 594
            or progress.get("failed") is not False):
        raise ValueError("Preflight_progress_not_complete")
    runtime = values["runtime.json"]
    if (runtime.get("model_id") != MODEL or runtime.get("model_revision") != MODEL_REVISION
            or runtime.get("sae_repo_id") != SAE_REPO or runtime.get("sae_revision") != SAE_REVISION
            or not typed_equal(runtime.get("layers_zero_based"), list(LAYERS))
            or runtime.get("head_dtype") != "torch.bfloat16"
            or runtime.get("state_dtype") != "torch.bfloat16"
            or runtime.get("sae_dtype") != "torch.float32" or runtime.get("use_cache") is not True
            or runtime.get("job_source_sha256") != archived_job_sha
            or runtime.get("model_provenance", {}).get("config_sha256") != MODEL_CONFIG_SHA256
            or runtime.get("model_provenance", {}).get("attn_implementation_actual") != "sdpa"
            or runtime.get("causal_interpretation_allowed") is not False):
        raise ValueError("Preflight_runtime_metadata_mismatch")
    proofs = values["sae_provenance.json"]
    if len(proofs) != 4 or {proof.get("layer") for proof in proofs} != set(LAYERS):
        raise ValueError("Preflight_all_four_SAE_sources_required")
    for proof in proofs:
        if (type(proof.get("layer")) is not int or proof["layer"] not in LAYERS
                or proof.get("repo_id") != SAE_REPO or proof.get("revision") != SAE_REVISION
                or proof.get("config_sha256") != SAE_CONFIG_SHA256
                or proof.get("training_model_id") != TRAINING_MODEL
                or any(type(proof.get(field)) is not int
                       for field in ("d_model", "d_sae", "top_k", "file_size_bytes"))
                or proof.get("d_model") != 4096 or proof.get("d_sae") != 65536
                or proof.get("top_k") != 50 or proof.get("hook_point") != "resid_post"
                or proof.get("dtype") != "torch.float32"
                or proof.get("file_size_bytes") != preflight.SAE_FILE_BYTES
                or proof.get("file_sha256") != preflight.SAE_FILE_SHA256[proof["layer"]]
                or set(proof.get("tensor_sha256", {})) != {"W_enc", "W_dec", "b_enc", "b_dec"}
                or any(not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                       for digest in proof["tensor_sha256"].values())):
            raise ValueError("Preflight_pinned_SAE_provenance_mismatch")
    summary = preflight.descriptive_summary(baselines, rows, metrics, complete=True,
                                           identity_checks=recomputed_checks)
    if not typed_equal(summary, values["summary.json"]):
        raise ValueError("Preflight_summary_recompute_mismatch")
    return {"technical_audit": "passed", "scientific_sae_trust_established": False,
            "causal_interpretation_allowed": False, "feature_selection_allowed": False,
            "automatic_reuse_allowed": False, "baselines": 66, "responses": 528,
            "total_generations": 594, "identity": 264, "reconstruction": 264,
            "archive_sha256": receipt["archive_sha256"], "file_sha256": hashes,
            "submitted_source_zip_sha256": sha256(source_archive_bytes),
            "tensor_sha256": tensor_hashes, "descriptive_summary": summary}


def analyze_run(run_dir, *, root=ROOT):
    proof = audit_run(run_dir, root=root)
    artifacts = Path(run_dir) / "artifacts"
    baselines = json.loads((artifacts / "baselines.json").read_bytes())
    rows = json.loads((artifacts / "responses.json").read_bytes())
    all_rows = baselines + rows
    result = {
        "run_name": NAME, "run_dir": str(Path(run_dir).resolve()), "layer": None,
        "job": "sae_domain_transfer_preflight", "evaluation_role": ROLE, "groups": [],
        "status": "completed_descriptive_preflight",
        "summary": proof["descriptive_summary"],
        "counts": {"baselines": 66, "responses": 528, "interventions": 528,
                   "cases": 66, "identity": 264,
                   "reconstruction_only": 264, "total_generated_responses": 594,
                   "truncated": sum(row["hit_max_tokens"] for row in all_rows),
                   "invalid_numeric": sum(not row["valid_complete_answer"] for row in all_rows),
                   "invalid": sum(not row["valid_complete_answer"] and not row["hit_max_tokens"]
                                  for row in all_rows)},
        "signals": {"feature_discovery_candidate_pairs": 0,
                    "development_lure_rescue_case_arms": 0,
                    "heldout_trap_lure_rescue_case_arms": 0,
                    "preflight_passed_technical": 1,
                    "scientific_sae_trust_established": 0},
        "timing": {"generation_seconds": sum(row["elapsed_seconds"] for row in all_rows),
                   "elapsed_seconds": json.loads((artifacts / "progress.json").read_bytes())[
                       "elapsed_seconds"]},
        "descriptive_reconstruction_diagnostic": proof["descriptive_summary"],
        "preflight_audit": proof, "causal_interpretation_allowed": False,
        "feature_selection_allowed": False, "automatic_reuse_allowed": False,
        "interpretation_limit": LIMITATION,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return {"audit": proof, "signals": result["signals"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--apply", action="store_true")
    auditing = parser.add_mutually_exclusive_group()
    auditing.add_argument("--audit-run", type=Path)
    auditing.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analysis cannot append the queue")
    result = (audit_run(args.audit_run) if args.audit_run else
              analyze_run(args.analyze_run) if args.analyze_run else
              prepare(args.queue, apply=args.apply))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

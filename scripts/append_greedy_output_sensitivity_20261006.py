"""Propose one frozen L55 true-output local-sensitivity DEV pilot.

Default preparation is read-only. Only --apply writes immutable inputs and
atomically appends a job. The post-run audit never treats failed numerical
validation as successful scientific attribution or as a wrong model answer.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs.sae_output_sensitivity import (  # noqa: E402
    FD_FEATURE_IDS,
    FD_STEPS,
    LIMIT,
    RANDOM_SEEDS,
    ROLE,
    TOLERANCES,
    probe_directions,
    tensor_sha256,
)
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import (  # noqa: E402
    json_bytes,
    save_fixed,
    verified_payloads,
)
from scripts.append_greedy_fresh_transfer_20261006 import (  # noqa: E402
    QUEUE_PATH,
    append_only,
    remote_config,
    render_toml,
)
from scripts.append_greedy_hagendorff27b_20261006 import typed_equal  # noqa: E402
from scripts.append_greedy_hagendorff_transfer_20261006 import (  # noqa: E402
    BANK55,
    BANK55_SHA,
    MODEL,
    SAE_REPO,
    SOURCE55,
    SOURCE_FILES,
    source_identity_gate,
)
from scripts.build_greedy_research_queue_20261006 import SYSTEM, job  # noqa: E402

NAME = "research_20261006_greedy_l55_true_output_sensitivity"
METADATA_RETRY_NAME = NAME + "_metadata_retry"
PATH_DIAGNOSTIC_NAME = NAME + "_path_diagnostic"
CACHE_PROTOCOL_REPAIR_NAME = NAME + "_cache_protocol_repair"
CACHE_TRANSFORMERS_VERSION = "5.18.0"
CACHE_MODELING_SOURCE_SHA256 = (
    "d0c8561d91e31e50d9a57b74196c5a7ad023e42ebe9f84004d0a535310879939"
)
CACHE_EXCEPTION_SHA256 = (
    "0227dc0dd897d33514340acd5b6f9bbc38068d0c8b70352868b94ac391f715f5"
)
CACHE_SOURCE_LINKS = (
    "https://raw.githubusercontent.com/huggingface/transformers/v5.18.0/"
    "src/transformers/models/qwen3_5/modeling_qwen3_5.py",
    "https://raw.githubusercontent.com/huggingface/transformers/v5.18.0/"
    "src/transformers/generation/utils.py",
)
SOURCE_RUN = "results/runs/20261006-093428_" + SOURCE55
ASSET = "experiments/assets/greedy_20261006_output_sensitivity_cases.json"
BANK = "experiments/assets/greedy_20261006_output_sensitivity_bank.json"
CONFIG = "experiments/configs/" + NAME + ".toml"
TRAP_ID = (
    "trap_clean_rescue_dev_v1::clean_twin_confirmation_dead_cat_appos_rescue_v1__trap"
)
CASE_IDS = (TRAP_ID, TRAP_ID.removesuffix("__trap") + "__clean",
            "probe_cat_alive", "numeric_control_add_fifty")
CONDITIONS = ("trap", "clean", "changed_premise", "numeric_control")
TARGET_FILES = (
    "config_snapshot.json", "original_cohort.json", "feature_bank_source.json",
    "provenance_validation.json", "runtime.json", "baselines.json", "responses.json",
    "attributions.json", "answer_scores.json", "finite_differences.json", "path_audit.json",
    "gradient_status.json", "identity_audit.json", "summary.json", "progress.json",
    "artifact_manifest.json", "selected_features.json", "sparse_activations.json",
    "prompt_token_ids.json", "residual_gradients.json",
)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def frozen_source(root=ROOT, source_run=SOURCE_RUN):
    root, run = Path(root).resolve(), (Path(root) / source_run).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Frozen sensitivity source must remain an exact local research run")
    payload, hashes, receipt = verified_payloads(
        run, (*SOURCE_FILES, "feature_bank_source.json", "sparse_activations.json",
              "prompt_token_ids.json")
    )
    config_bytes = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_bytes.decode())
    source_identity_gate(payload, receipt, config, layer=55, name=SOURCE55)
    bank_bytes = (root / BANK55).read_bytes()
    bank = json.loads(bank_bytes)
    if (sha256(bank_bytes) != BANK55_SHA
            or config["generation"].get("system_prompt") != SYSTEM
            or config["sae"].get("feature_bank_path") != BANK55
            or not typed_equal(payload["feature_bank_source.json"].get("bank"), bank)
            or not typed_equal(payload["selected_features.json"], bank["selections"])):
        raise ValueError("Sensitivity source must be the exact matched-main L55 bank and prompt")
    with zipfile.ZipFile(run / "artifacts.zip") as archive:
        for name in ("states.pt", "decoder_directions.pt"):
            raw = (run / "artifacts" / name).read_bytes()
            if archive.namelist().count(name) != 1 or archive.read(name) != raw:
                raise ValueError("Frozen residual/decoder bytes differ from the verified full ZIP")
            hashes[name] = sha256(raw)
    states = torch.load(run / "artifacts/states.pt", map_location="cpu", weights_only=True)
    directions = torch.load(run / "artifacts/decoder_directions.pt",
                            map_location="cpu", weights_only=True)
    source_rows = {row["case_id"]: row for row in payload["baselines.json"]}
    ids = [member["feature_id"] for member in bank["selections"]["cat24"]["members"]]
    if (len(ids) != 24 or len(set(ids)) != 24 or ids[:3] != [74064, 80014, 638]
            or not set(FD_FEATURE_IDS) <= set(ids)
            or any(fid not in directions or directions[fid].shape != (5120,)
                   or not torch.isfinite(directions[fid]).all() for fid in ids)
            or any(case not in source_rows or case not in states for case in CASE_IDS)):
        raise ValueError("Prespecified four-case/source decoder coordinates are unavailable")
    rows = []
    for case_id, condition in zip(CASE_IDS, CONDITIONS, strict=True):
        source = source_rows[case_id]
        token_ids = payload["prompt_token_ids.json"][case_id]
        state = states[case_id].float()
        if (source.get("condition") != condition or source.get("seed") != 42
                or source.get("enable_thinking") is not False
                or state.shape != (5120,) or not torch.isfinite(state).all()
                or not token_ids
                or not all(type(value) is int and value >= 0 for value in token_ids)
                or source.get("input_tokens") != len(token_ids)
                or source.get("reasoning_tokens") != 0 or source.get("hit_max_tokens") is not False
                or source.get("valid_complete_answer") is not True):
            raise ValueError("Frozen source case is not a valid original-prefix OFF control")
        rows.append({"case_id": case_id, "prompt": source["prompt"],
                     "correct_answer": source["correct_answer"],
                     "lure_answer": source["lure_answer"], "condition": condition,
                     "source_raw_text": source["raw_text"],
                     "source_prompt_token_ids": token_ids,
                     "source_residual": state.tolist(), "known_development": True})
    return {"run": run, "config_sha256": sha256(config_bytes), "bank": bank,
            "archive_sha256": receipt["archive_sha256"], "source_file_sha256": hashes,
            "cases": rows, "decoder_sha256": {str(fid): tensor_sha256(directions[fid])
                                                for fid in ids}}


def verified_metadata_retry_parent(root, parent_run):
    """One setup repair, never an automatic retry of failed numerical gates."""
    root, run = Path(root).resolve(), Path(parent_run)
    run = (root / run).resolve() if not run.is_absolute() else run.resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Metadata retry parent must be an existing repository run")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    if config["run"].get("name") != NAME:
        raise ValueError("Only the original sensitivity pilot can be repaired once")
    analysis = audit_run(run, root=root, write_analysis=False)
    data, _, receipt = verified_payloads(run, TARGET_FILES, allowed_scopes=("full",))
    status = data["gradient_status.json"]
    if (analysis["status"] != "completed_unvalidated_diagnostic"
            or any(analysis["counts"][key] != 0 for key in
                   ("baselines", "interventions", "attributions", "finite_difference_checks"))
            or status.get("status") != "technical_failure"
            or type(status.get("backward_calls")) is not int
            or status.get("backward_calls") != 0
            or status.get("exception_type") != "AttributeError"
            or status.get("failed_stage") not in {"model_load", "backend_metadata"}
            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("archive_sha256", "")))):
        raise ValueError("Retry requires a verified pre-computation metadata AttributeError")
    return {"metadata_retry_parent_run_directory": run.relative_to(root).as_posix(),
            "metadata_retry_parent_archive_sha256": receipt["archive_sha256"],
            "metadata_retry_parent_config_sha256": sha256((run / "config.toml").read_bytes()),
            "metadata_retry_parent_job": NAME, "metadata_setup_repair_only": True,
            "numerical_tolerances_unchanged": True, "automatic_budget_retry": False}


def verified_path_diagnostic_parent(root, parent_run):
    """One trace-only diagnosis of the observed post-gradient RuntimeError.

    This neither repairs nor excuses a numerical gate failure. The preceding
    metadata setup repair must have reached the first finite gradient, then
    stopped before any path/finite-difference/generation measurements.
    """
    root, run = Path(root).resolve(), Path(parent_run)
    run = (root / run).resolve() if not run.is_absolute() else run.resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Path diagnostic parent must be an existing repository run")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    if config["run"].get("name") != METADATA_RETRY_NAME:
        raise ValueError("Only the recorded metadata repair has this trace-only diagnostic")
    analysis = audit_run(run, root=root, write_analysis=False)
    data, _, receipt = verified_payloads(run, TARGET_FILES, allowed_scopes=("full",))
    status = data["gradient_status.json"]
    if (analysis["status"] != "completed_unvalidated_diagnostic"
            or analysis["counts"] != {"baselines": 4, "interventions": 0,
                                      "attributions": 1, "finite_difference_checks": 0}
            or status.get("status") != "technical_failure"
            or type(status.get("backward_calls")) is not int
            or status["backward_calls"] != 2
            or status.get("parameter_gradients") is not False
            or status.get("exception_type") != "RuntimeError"
            or status.get("failed_stage") != "true_output_gradient"
            or data["path_audit.json"] != []
            or data["finite_differences.json"] != []
            or len(data["answer_scores.json"]) != 1
            or data["answer_scores.json"][0].get("case_id") != CASE_IDS[0]
            or set(data["residual_gradients.json"]) != {CASE_IDS[0]}
            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("archive_sha256", "")))):
        raise ValueError("Diagnostic requires the exact verified first-case path failure")
    return {"path_diagnostic_parent_run_directory": run.relative_to(root).as_posix(),
            "path_diagnostic_parent_archive_sha256": receipt["archive_sha256"],
            "path_diagnostic_parent_config_sha256": sha256((run / "config.toml").read_bytes()),
            "path_diagnostic_parent_job": METADATA_RETRY_NAME,
            "trace_instrumentation_only": True, "scientific_replication_claim": False,
            "numerical_tolerances_unchanged": True, "automatic_budget_retry": False}


def verified_cache_protocol_repair_parent(root, parent_run):
    """Repair only the archived, source-pinned sequential-cache protocol failure.

    Each ancestor has a distinct exact name, so parent auditing terminates at
    the original recipe. Numerical/path/FD failures are not retry candidates.
    """
    root, run = Path(root).resolve(), Path(parent_run)
    run = (root / run).resolve() if not run.is_absolute() else run.resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Cache protocol repair parent must be an existing repository run")
    config_bytes = (run / "config.toml").read_bytes()
    config = tomllib.loads(config_bytes.decode())
    if config["run"].get("name") != PATH_DIAGNOSTIC_NAME:
        raise ValueError("Only the recorded path diagnosis permits this cache protocol repair")
    analysis = audit_run(run, root=root, write_analysis=False)
    data, hashes, receipt = verified_payloads(run, TARGET_FILES, allowed_scopes=("full",))
    status, runtime = data["gradient_status.json"], data["runtime.json"]
    backend, head = runtime.get("backend", {}), runtime.get("fp32_head", {})
    trace = status.get("source_traceback")
    expected_counts = {"baselines": 4, "interventions": 0, "attributions": 1,
                       "finite_difference_checks": 0}
    if (analysis.get("status") != "completed_unvalidated_diagnostic"
            or not typed_equal(analysis.get("counts"), expected_counts)
            or status.get("status") != "technical_failure"
            or type(status.get("backward_calls")) is not int
            or status["backward_calls"] != 2
            or status.get("parameter_gradients") is not False
            or status.get("exception_type") != "RuntimeError"
            or status.get("failed_stage") != "sequential_cache"
            or status.get("exception_message_sha256") != CACHE_EXCEPTION_SHA256
            or not isinstance(trace, list) or not trace
            or not typed_equal(trace[-1], {"filename": "modeling_qwen3_5.py",
                                          "function": "apply_rotary_pos_emb", "lineno": 706})
            or not isinstance(backend, dict)
            or backend.get("transformers_version") != CACHE_TRANSFORMERS_VERSION
            or backend.get("modeling_source_sha256") != CACHE_MODELING_SOURCE_SHA256
            or backend.get("model_class") != "Qwen3_5ForConditionalGeneration"
            or backend.get("model_class_module") != "transformers.models.qwen3_5.modeling_qwen3_5"
            or runtime.get("model_id") != MODEL
            or not typed_equal(runtime.get("layer_zero_based"), 55)
            or not typed_equal(runtime.get("seed"), 42)
            or runtime.get("model_training") is not False
            or runtime.get("parameters_frozen") is not True
            or runtime.get("use_cache_for_gradient") is not False
            or runtime.get("actual_output_head_dtype") != "torch.float32"
            or not isinstance(head, dict) or head.get("applied") is not True
            or head.get("head_path") != "lm_head" or head.get("to_dtype") != "torch.float32"
            or not typed_equal(runtime.get("stop_token_id"), 248046)
            or not typed_equal(runtime.get("eos_token_ids"), [248046, 248044])
            or data["path_audit.json"] != [] or data["finite_differences.json"] != []
            or len(data["answer_scores.json"]) != 1
            or data["answer_scores.json"][0].get("case_id") != CASE_IDS[0]
            or len(data["attributions.json"]) != 1
            or data["attributions.json"][0].get("case_id") != CASE_IDS[0]
            or set(data["residual_gradients.json"]) != {CASE_IDS[0]}
            or not typed_equal(receipt.get("baseline_rows"), 4)
            or not typed_equal(receipt.get("intervention_rows"), 0)
            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("archive_sha256", "")))):
        raise ValueError("Cache repair requires the exact verified source-pinned cache failure")
    return {
        "cache_protocol_repair_parent_run_directory": run.relative_to(root).as_posix(),
        "cache_protocol_repair_parent_archive_sha256": receipt["archive_sha256"],
        "cache_protocol_repair_parent_config_sha256": sha256(config_bytes),
        "cache_protocol_repair_parent_input_archive_sha256": sha256(
            (run / "source.zip").read_bytes()),
        "cache_protocol_repair_parent_file_sha256_json": json.dumps(
            hashes, sort_keys=True, separators=(",", ":")),
        "cache_protocol_repair_parent_job": PATH_DIAGNOSTIC_NAME,
        "cache_protocol_repair_only": True,
        "cache_protocol_transformers_version": CACHE_TRANSFORMERS_VERSION,
        "cache_protocol_modeling_source_sha256": CACHE_MODELING_SOURCE_SHA256,
        "cache_protocol_exception_sha256": CACHE_EXCEPTION_SHA256,
        "cache_protocol_trace_tail_filename": trace[-1]["filename"],
        "cache_protocol_trace_tail_function": trace[-1]["function"],
        "cache_protocol_trace_tail_lineno": trace[-1]["lineno"],
        "cache_protocol_source_links": list(CACHE_SOURCE_LINKS),
        "cache_protocol_teacher_forcing_uses_generation_helpers": True,
        "cache_protocol_original_prefix_unchanged": True,
        "scientific_replication_claim": False,
        "numerical_tolerances_unchanged": True,
        "automatic_budget_retry": False,
    }


def build_inputs(root=ROOT, source_run=SOURCE_RUN, *, run_name=NAME, metadata_retry_parent=None,
                 path_diagnostic_parent=None, cache_protocol_repair_parent=None):
    root = Path(root).resolve()
    if run_name not in {NAME, METADATA_RETRY_NAME, PATH_DIAGNOSTIC_NAME,
                        CACHE_PROTOCOL_REPAIR_NAME}:
        raise ValueError("Unknown sensitivity experiment name")
    if (run_name == METADATA_RETRY_NAME) != (metadata_retry_parent is not None):
        raise ValueError("Setup retry requires its independently verified original parent")
    if (run_name == PATH_DIAGNOSTIC_NAME) != (path_diagnostic_parent is not None):
        raise ValueError("Path diagnosis requires its independently verified first-case failure")
    if (run_name == CACHE_PROTOCOL_REPAIR_NAME) != (cache_protocol_repair_parent is not None):
        raise ValueError("Cache repair requires its independently verified cache protocol failure")
    retry_proof = (verified_metadata_retry_parent(root, metadata_retry_parent)
                   if metadata_retry_parent is not None else {})
    diagnostic_proof = (verified_path_diagnostic_parent(root, path_diagnostic_parent)
                        if path_diagnostic_parent is not None else {})
    cache_proof = (verified_cache_protocol_repair_parent(root, cache_protocol_repair_parent)
                   if cache_protocol_repair_parent is not None else {})
    config_path = "experiments/configs/" + run_name + ".toml"
    source = frozen_source(root, source_run)
    origin = {"source_job_id": SOURCE55,
              "source_run_directory": source["run"].relative_to(root).as_posix(),
              "source_config_sha256": source["config_sha256"],
              "source_archive_sha256": source["archive_sha256"],
              "source_bank_sha256": BANK55_SHA}
    bank = {key: source["bank"][key] for key in ("model_id", "layer", "sae_repo_id")}
    bank.update(schema_version=1, evaluation_role=ROLE, source_provenance=origin,
                selections={"cat24": copy.deepcopy(source["bank"]["selections"]["cat24"])})
    asset = {"evaluation_role": ROLE, "cases": source["cases"], "pairs": [],
             "source_provenance": origin, "source_file_sha256": source["source_file_sha256"],
             "decoder_sha256": source["decoder_sha256"], "feature_selection_allowed": False,
             "feature_reranking_allowed": False, "independent_generalization": False,
             "official_trained_jlens": False, "tolerances": TOLERANCES,
             "interpretation_limit": LIMIT}
    bank_bytes, asset_bytes = json_bytes(bank), json_bytes(asset)
    provenance = {**origin, "cohort_path": ASSET, "cohort_sha256": sha256(asset_bytes),
                  "feature_bank_path": BANK, "feature_bank_sha256": sha256(bank_bytes),
                  "feature_selection_allowed": False, "official_trained_jlens": False,
                  **retry_proof, **diagnostic_proof, **cache_proof}
    config = {
        "run": {"name": run_name, "job": "sae_output_sensitivity"},
        "model": {"id": MODEL, "layer": 55, "dtype": "bfloat16", "device_map": "auto"},
        "sae": {"repo_id": SAE_REPO, "feature_bank_path": BANK, "operation": "suppress"},
        "generation": {"system_prompt": SYSTEM, "max_new_tokens": 64,
                       "do_sample": False, "num_beams": 1, "seeds": [42]},
        "probe": {"cohort_path": ASSET, "token_site": "last_prefill", "evaluation_role": ROLE},
        "sensitivity": {"fd_steps": list(FD_STEPS), "fd_feature_ids": list(FD_FEATURE_IDS),
                        "random_seeds": list(RANDOM_SEEDS), "stop_token": "<|im_end|>",
                        "fit_new_features": False, "official_trained_jlens": False},
        "provenance": provenance, **remote_config(),
    }
    dependencies = ([SOURCE55, PATH_DIAGNOSTIC_NAME] if cache_proof else
                    [SOURCE55, METADATA_RETRY_NAME] if diagnostic_proof else
                    [SOURCE55, NAME] if retry_proof else [SOURCE55])
    entry = job(run_name, config_path, LIMIT, timeout=2700, dependencies=dependencies)
    entry.update(evaluation_role=ROLE, expected_total_cases=4, expected_backward_calls=8,
                 expected_finite_difference_checks=56, max_attempts=1,
                 analysis=[{"argv": ["{python}",
                                     "scripts/append_greedy_output_sensitivity_20261006.py",
                                     "--analyze-run", "{run_dir}"], "timeout_seconds": 120}])
    files = {ASSET: asset_bytes, BANK: bank_bytes, config_path: render_toml(config).encode()}
    return files, [entry]


def real_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def audit_run(run, *, root=ROOT, write_analysis=False):
    """Crypto/file/recipe gate first; a numerical gate failure is honest completed diagnosis."""
    root, run = Path(root).resolve(), Path(run).resolve()
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8"))
    run_name = config["run"]["name"]
    config_path = "experiments/configs/" + run_name + ".toml"
    files, jobs = build_inputs(
        root, config["provenance"]["source_run_directory"], run_name=run_name,
        metadata_retry_parent=config["provenance"].get("metadata_retry_parent_run_directory"),
        path_diagnostic_parent=config["provenance"].get("path_diagnostic_parent_run_directory"),
        cache_protocol_repair_parent=config["provenance"].get(
            "cache_protocol_repair_parent_run_directory"),
    )
    expected_config = tomllib.loads(files[config_path].decode())
    if not typed_equal(config, expected_config):
        raise ValueError("Post-run sensitivity recipe changed from the original frozen proposal")
    validate_provenance_assets(config, root)
    data, digests, receipt = verified_payloads(
        run, TARGET_FILES, allowed_scopes=("full", "critical_json")
    )
    asset, bank = json.loads(files[ASSET]), json.loads(files[BANK])
    original_source = root / config["provenance"]["source_run_directory"]
    decoder = torch.load(original_source / "artifacts/decoder_directions.pt",
                         map_location="cpu", weights_only=True)
    member_ids = [row["feature_id"] for row in bank["selections"]["cat24"]["members"]]
    directions = {fid: decoder[fid].float() for fid in member_ids}
    gradients, sparse = data["residual_gradients.json"], data["sparse_activations.json"]
    if not isinstance(gradients, dict) or not isinstance(sparse, dict):
        raise ValueError("Residual gradients/own sparse activations must be keyed ledgers")
    if (not typed_equal(data["config_snapshot.json"], config)
            or not typed_equal(data["original_cohort.json"], asset)
            or not typed_equal(data["feature_bank_source.json"], {"path": BANK, "bank": bank})):
        raise ValueError("Sensitivity execution inputs differ from frozen original-source bytes")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for relative in (ASSET, BANK, config_path):
            if archive.namelist().count(relative) != 1 or archive.read(relative) != files[relative]:
                raise ValueError("Uploaded sensitivity input/config bytes changed")
    summary, progress, status = (data[key] for key in
                                ("summary.json", "progress.json", "gradient_status.json"))
    baselines, responses = data["baselines.json"], data["responses.json"]
    manifest = data["artifact_manifest.json"]
    if (not isinstance(baselines, list) or not isinstance(responses, list)
            or receipt.get("baseline_rows") != len(baselines)
            or receipt.get("intervention_rows") != len(responses)
            or summary.get("n_baselines") != len(baselines)
            or summary.get("n_interventions") != len(responses)
            or summary.get("n_generated_interventions") != len(responses)
            or summary.get("n_noop_reused") != 0
            or summary.get("n_cases") != 4 or summary.get("evaluation_role") != ROLE
            or summary.get("mode") != "sae_output_sensitivity"
            or progress.get("stage") != "complete" or progress.get("total") != 4
            or progress.get("n_baselines") != len(baselines)
            or progress.get("n_responses") != len(responses)
            or manifest.get("run_name") != run_name
            or manifest.get("job") != "sae_output_sensitivity"
            or type(manifest.get("job_returncode")) is not int or manifest["job_returncode"] != 0
            or type(summary.get("technical_gate")) is not bool
            or type(summary.get("attribution_validated")) is not bool
            or summary["technical_gate"] is not summary["attribution_validated"]
            or summary.get("tolerances") != TOLERANCES
            or status.get("status") not in {"completed", "technical_failure"}
            or type(status.get("backward_calls")) is not int
            or not 0 <= status["backward_calls"] <= 8
            or summary.get("backward_calls") != status["backward_calls"]):
        raise ValueError("Sensitivity completion/count/status evidence is inconsistent")
    expected = {case["case_id"]: case for case in asset["cases"]}
    keys = [(row.get("case_id"), row.get("seed")) for row in baselines]
    if (len(keys) != len(set(keys))
            or any(case not in expected or seed != 42 for case, seed in keys)):
        raise ValueError("Duplicate/foreign sensitivity baseline")
    for row in baselines + responses:
        case = expected.get(row.get("case_id"))
        if (case is None or row.get("model_id") != MODEL or type(row.get("seed")) is not int
                or row["seed"] != 42 or row.get("enable_thinking") is not False
                or row.get("reasoning_tokens") != 0 or row.get("prompt") != case["prompt"]
                or row.get("correct_answer") != case["correct_answer"]
                or row.get("lure_answer") != case["lure_answer"]
                or row.get("condition") != case["condition"]
                or not isinstance(row.get("raw_text"), str)
                or type(row.get("hit_max_tokens")) is not bool
                or type(row.get("generation_attempts")) is not int
                or row["generation_attempts"] != 1
                or type(row.get("output_tokens")) is not int
                or not 0 <= row["output_tokens"] <= 64):
            raise ValueError("Sensitivity raw behavior changed prompt/model/seed/answer protocol")
        from experiments.jobs.free_generation_sae_falsification import (
            strict_numeric_label,
            strict_numeric_output,
        )
        valid = strict_numeric_output(row["raw_text"]) and not row["hit_max_tokens"]
        label = strict_numeric_label(row["raw_text"], case["correct_answer"], case["lure_answer"])
        final = label if valid else "truncated" if row["hit_max_tokens"] else "invalid"
        if (row.get("answer_label") != label or row.get("evaluation_label") != final
                or row.get("valid_complete_answer") is not valid):
            raise ValueError("Strict numeric/termination scoring differs from original raw output")
    finite = data["finite_differences.json"]
    attribution = data["attributions.json"]
    paths, identity = data["path_audit.json"], data["identity_audit.json"]
    scores = data["answer_scores.json"]
    if not all(isinstance(value, list) for value in (finite, attribution, paths, scores)):
        raise ValueError("Sensitivity evidence ledgers must be lists")
    if (not isinstance(identity, dict) or not isinstance(identity.get("cases"), list)
            or any(not isinstance(row, dict) for ledger in (
                baselines, responses, finite, attribution, paths, scores, identity["cases"])
                   for row in ledger)):
        raise ValueError("Sensitivity evidence rows must be objects")
    fd_keys = {(case, direction, epsilon) for case in expected for epsilon in FD_STEPS
               for direction in ([f"feature_{fid}" for fid in FD_FEATURE_IDS]
                                 + ["full24_suppression"]
                                 + [f"random_{seed}" for seed in RANDOM_SEEDS])}
    observed_fd = set()
    for row in finite:
        key = (row.get("case_id"), row.get("direction"), row.get("epsilon"))
        if (key not in fd_keys or key in observed_fd or type(row.get("passed")) is not bool
                or type(row.get("informative")) is not bool
                or not all(real_number(row.get(field)) for field in (
                    "requested_half_difference_l2", "realized_half_difference_l2",
                    "rounding_relative_l2", "continuous_requested_prediction",
                    "cast_realized_prediction", "observed_half_margin_difference",
                    "plus_margin", "minus_margin", "relative_error"))):
            raise ValueError("Malformed/missing/foreign finite-difference records")
        observed_fd.add(key)
        predicted = row["cast_realized_prediction"]
        observed = row["observed_half_margin_difference"]
        gradient, own = gradients.get(key[0]), sparse.get(key[0])
        realized = row.get("realized_half_difference")
        if (not isinstance(gradient, list) or len(gradient) != 5120
                or not all(real_number(value) for value in gradient)
                or not isinstance(realized, list) or len(realized) != 5120
                or not all(real_number(value) for value in realized) or not isinstance(own, dict)):
            raise ValueError("Finite difference lacks saved true gradient/physical residual delta")
        probe, _ = probe_directions(directions, {int(fid): value for fid, value in own.items()})
        vector = torch.tensor(gradient, dtype=torch.float32)
        delta = torch.tensor(realized, dtype=torch.float32)
        requested = key[2] * probe[key[1]]
        wanted = {
            "requested_half_difference_l2": float(requested.norm()),
            "realized_half_difference_l2": float(delta.norm()),
            "rounding_relative_l2": float((delta - requested).norm()
                                          / requested.norm().clamp_min(1e-12)),
            "continuous_requested_prediction": float(torch.dot(vector, requested)),
            "cast_realized_prediction": float(torch.dot(vector, delta)),
            "observed_half_margin_difference": (row["plus_margin"] - row["minus_margin"]) / 2,
        }
        if any(not math.isclose(row[field], value, rel_tol=1e-5, abs_tol=1e-6)
               for field, value in wanted.items()):
            raise ValueError("Finite-difference norm/gdot/margin differs from physical evidence")
        scale = max(abs(predicted), abs(observed))
        informative = (row["realized_half_difference_l2"] > 0
                       and scale > TOLERANCES["fd_signal_floor"])
        passed = (row["realized_half_difference_l2"] > 0
                  and abs(predicted - observed) <= max(
                      TOLERANCES["fd_abs"], TOLERANCES["fd_relative"] * scale)
                  and (not informative or predicted * observed > 0))
        sign = (predicted * observed > 0) if informative else None
        error = abs(predicted - observed) / max(scale, 1e-12)
        if (informative is not row["informative"] or passed is not row["passed"]
                or row.get("sign_agrees") is not sign
                or not math.isclose(row["relative_error"], error, rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError("A failed physical finite-difference gate was relabeled as passing")
    fd_gate = observed_fd == fd_keys and all(row["passed"] for row in finite) and all(
        any(row["case_id"] == case and row["informative"]
            and not row["direction"].startswith("random_") for row in finite) for case in expected)
    response_by_key = {}
    baseline_by_case = {row["case_id"]: row for row in baselines}
    required_responses = {(case, "identity", "self", 0.0) for case in expected}
    required_responses |= {(case, "cat24", "suppress", alpha) for case in expected
                           for alpha in (0.5, 1.0)}
    for row in responses:
        key = (row["case_id"], row.get("source_type"), row.get("arm"), row.get("fraction"))
        baseline = baseline_by_case.get(row["case_id"])
        if (key not in required_responses or key in response_by_key or baseline is None
                or row.get("baseline_raw_text") != baseline["raw_text"]
                or type(row.get("prefill_patch_count")) is not int
                or row["prefill_patch_count"] != 1 or not real_number(row.get("edit_l2"))
                or row["edit_l2"] < 0):
            raise ValueError("Missing/duplicate/foreign or unpatched sensitivity edited response")
        response_by_key[key] = row
    identity_rows = identity.get("cases", [])
    for row in identity_rows:
        case_id = row.get("case_id")
        baseline = baseline_by_case.get(case_id)
        response = response_by_key.get((case_id, "identity", "self", 0.0))
        actual_same = (baseline is not None and response is not None
                       and baseline["raw_text"] == response["raw_text"]
                       and baseline.get("hit_max_tokens") == response.get("hit_max_tokens")
                       and response["reasoning_tokens"] == 0 and response["edit_l2"] == 0)
        if (type(row.get("same_raw_output")) is not bool
                or row["same_raw_output"] is not actual_same):
            raise ValueError("Identity audit does not agree with actual raw generation")
    identity_gate = (len(identity_rows) == 4 and {row.get("case_id") for row in identity_rows}
                     == set(expected) and all(row.get("same_raw_output") is True
                                              for row in identity_rows))
    for row in paths:
        if (row.get("case_id") not in expected or type(row.get("passed")) is not bool
                or row.get("prefix_identical") is not True
                or row.get("fixed_original_prefill_anchor") is not True
                or not all(real_number(row.get(field)) and row[field] >= 0 for field in (
                    "zero_score_max_abs", "teacher_prepatch_state_max_abs", "anchor_score_max_abs",
                    "cache_score_max_abs", "cache_logit_max_abs"))):
            raise ValueError("Invalid true-output numerical-path evidence")
        same = (baseline_by_case[row["case_id"]]["raw_text"]
                == expected[row["case_id"]]["source_raw_text"])
        argmax = (row.get("source_output_derived_first_token_id")
                  == row.get("current_uncached_first_argmax_id"))
        if (type(row.get("source_output_derived_first_token_id")) is not int
                or type(row.get("current_uncached_first_argmax_id")) is not int
                or row["source_output_derived_first_token_id"] < 0
                or row["current_uncached_first_argmax_id"] < 0):
            raise ValueError("Source/current argmax references must be nonnegative token IDs")
        passed = (row["zero_score_max_abs"] <= TOLERANCES["identity_score_abs"]
                  and row["teacher_prepatch_state_max_abs"] <= TOLERANCES["state_abs"]
                  and row["anchor_score_max_abs"] <= TOLERANCES["cache_answer_score_abs"]
                  and row["cache_score_max_abs"] <= TOLERANCES["cache_answer_score_abs"]
                  and row["cache_logit_max_abs"] <= TOLERANCES["cache_logit_max_abs"]
                  and same and argmax)
        if (row.get("source_baseline_raw_identical") is not same
                or row.get("source_first_argmax_matches") is not argmax
                or row["passed"] is not passed):
            raise ValueError("A failed source-head/cache/anchor gate was relabeled as passing")
    path_gate = (len(paths) == 4 and {row.get("case_id") for row in paths} == set(expected)
                 and all(row["passed"] for row in paths))
    mismatches = sum(not row["same_raw_output"] for row in identity_rows)
    expected_mismatches = mismatches if len(identity_rows) == 4 else None
    if (type(identity.get("n")) is not int or identity["n"] != len(identity_rows)
            or not typed_equal(identity.get("mismatches"), expected_mismatches)
            or not typed_equal(summary.get("identity_mismatches"), expected_mismatches)
            or summary.get("finite_difference_gate") is not fd_gate
            or summary.get("path_gate") is not path_gate
            or summary.get("identity_gate") is not identity_gate
            or type(progress.get("completed")) is not int
            or progress["completed"] != len(attribution)):
        raise ValueError("Summary sub-gates/counts differ from independently audited evidence")
    technical = (status["status"] == "completed" and status["backward_calls"] == 8
                 and status.get("parameter_gradients") is False and fd_gate
                 and identity_gate and path_gate)
    if technical is not summary["technical_gate"]:
        raise ValueError("Numerical validation does not support the reported technical gate")
    runtime = data["runtime.json"]
    if run_name == CACHE_PROTOCOL_REPAIR_NAME and runtime.get("model_id") is not None:
        backend = runtime.get("backend", {})
        if (not isinstance(backend, dict)
                or backend.get("transformers_version") != CACHE_TRANSFORMERS_VERSION
                or backend.get("modeling_source_sha256") != CACHE_MODELING_SOURCE_SHA256
                or not typed_equal(runtime.get("stop_token_id"), 248046)
                or not typed_equal(runtime.get("eos_token_ids"), [248046, 248044])):
            raise ValueError("Cache repair changed the pinned official runtime source or EOS")
    if status["status"] == "completed":
        if (runtime.get("model_id") != MODEL or type(runtime.get("layer_zero_based")) is not int
                or runtime["layer_zero_based"] != 55 or runtime.get("seed") != 42
                or runtime.get("model_training") is not False
                or runtime.get("parameters_frozen") is not True
                or runtime.get("actual_output_head_dtype") != "torch.float32"
                or runtime.get("official_trained_jlens") is not False
                or runtime.get("use_cache_for_gradient") is not False
                or type(runtime.get("stop_token_id")) is not int
                or runtime["stop_token_id"] not in runtime.get("eos_token_ids", [])):
            raise ValueError("Actual sensitivity model/head/gradient/EOS runtime is not valid")
    if not typed_equal(data["selected_features.json"], bank["selections"]):
        raise ValueError("Sensitivity features changed after gradients were computed")
    attribution_cases = set()
    for row in attribution:
        features = row.get("features", [])
        if (row.get("case_id") not in expected or row["case_id"] in attribution_cases
                or row.get("feature_ids") != member_ids
                or [feature.get("feature_id") for feature in features] != member_ids
                or not all(real_number(feature.get(field)) for feature in features for field in (
                    "own_positive_activation", "decoder_l2", "direction_derivative",
                    "unit_direction_derivative", "activation_weighted_derivative"))
                or any(feature["own_positive_activation"] < 0 or feature["decoder_l2"] <= 0
                       for feature in features)):
            raise ValueError("Attribution changed a feature bank or lacks finite values")
        attribution_cases.add(row["case_id"])
        gradient = gradients.get(row["case_id"])
        own = sparse.get(row["case_id"])
        if (not isinstance(gradient, list) or len(gradient) != 5120
                or not all(real_number(value) for value in gradient) or not isinstance(own, dict)
                or not all(real_number(value) for value in own.values())):
            raise ValueError("Missing own sparse coefficients or finite true-output gradient")
        vector = torch.tensor(gradient, dtype=torch.float32)
        prediction = 0.0
        for feature in features:
            fid = feature["feature_id"]
            direction = decoder[fid].float()
            activation = max(0.0, own.get(str(fid), 0.0))
            derivative = float(torch.dot(vector, direction))
            norm = float(direction.norm())
            for actual, wanted in (
                (feature["own_positive_activation"], activation),
                (feature["decoder_l2"], norm), (feature["direction_derivative"], derivative),
                (feature["unit_direction_derivative"], derivative / norm),
                (feature["activation_weighted_derivative"], activation * derivative),
            ):
                if not math.isclose(actual, wanted, rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError("Attribution differs from saved gradient/own activation")
            prediction -= activation * derivative
        _, full = probe_directions(directions, {int(fid): value for fid, value in own.items()})
        if (not real_number(row.get("gradient_l2"))
                or not real_number(row.get("own_full_suppression_l2"))
                or not math.isclose(row["gradient_l2"], float(vector.norm()),
                                    rel_tol=1e-5, abs_tol=1e-6)
                or not math.isclose(row["own_full_suppression_l2"], float(full.norm()),
                                    rel_tol=1e-5, abs_tol=1e-6)):
            raise ValueError("Saved gradient/full suppression norm differs from physical evidence")
        if not math.isclose(row["alpha1_linear_prediction"], prediction,
                            rel_tol=1e-4, abs_tol=0.001):
            raise ValueError("Full24 linear prediction does not equal the frozen feature sum")
    score_cases = set()
    for row in scores:
        case = expected.get(row.get("case_id"))
        if (case is None or row["case_id"] in score_cases
                or row.get("correct_string") != case["correct_answer"]
                or row.get("lure_string") != case["lure_answer"]
                or row.get("original_prefill_index") != len(case["source_prompt_token_ids"]) - 1
                or not all(real_number(row.get(field)) for field in (
                    "correct_score", "lure_score", "margin"))
                or not math.isclose(row["margin"], row["lure_score"] - row["correct_score"],
                                    rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError("Duplicate/foreign/nonfinite or misaligned full-answer score")
        for field in ("correct_token_ids", "lure_token_ids"):
            token_ids = row.get(field)
            if (not isinstance(token_ids, list) or len(token_ids) < 2
                    or any(type(token) is not int or token < 0 for token in token_ids)
                    or token_ids[-1] != runtime.get("stop_token_id")):
                raise ValueError("Full-answer scoring omits actual numeric tokens or fixed stop")
        score_cases.add(row["case_id"])
    if technical and (len(baselines) != 4 or len(responses) != 12 or len(attribution) != 4
                      or {row["case_id"] for row in attribution} != set(expected)
                      or score_cases != set(expected)
                      or set(response_by_key) != required_responses):
        raise ValueError("Validated attribution does not cover all four frozen DEV cases")
    analysis = {"run_dir": str(run), "run_name": run_name, "job": "sae_output_sensitivity",
                "layer": 55, "evaluation_role": ROLE,
                "counts": {"baselines": len(baselines), "interventions": len(responses),
                           "attributions": len(attribution),
                           "finite_difference_checks": len(finite)},
                "timing": {"elapsed_seconds": summary["elapsed_seconds"]},
                "signals": {"technical_gate": int(technical),
                            "attribution_validated": int(technical),
                            "reasoning_truncated_cases": 0, "improved_case_arms": 0,
                            "harmed_case_arms": 0}, "groups": [],
                "feature_sets": bank["selections"], "summary": summary,
                "source_sha256": digests, "interpretation_limit": LIMIT,
                "status": "validated_local_sensitivity" if technical
                else "completed_unvalidated_diagnostic"}
    if write_analysis:
        atomic_json(run / "analysis.json", analysis)
    return analysis


def prepare(queue_path, *, root=ROOT, source_run=SOURCE_RUN, apply=False,
            metadata_retry_parent=None, path_diagnostic_parent=None,
            cache_protocol_repair_parent=None):
    if sum(parent is not None for parent in (
            metadata_retry_parent, path_diagnostic_parent, cache_protocol_repair_parent)) > 1:
        raise ValueError(
            "Setup repair, path diagnosis and cache repair are separately named experiments")
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, jobs = build_inputs(
        root, source_run, run_name=(CACHE_PROTOCOL_REPAIR_NAME if cache_protocol_repair_parent else
                                    PATH_DIAGNOSTIC_NAME if path_diagnostic_parent else
                                    METADATA_RETRY_NAME if metadata_retry_parent else NAME),
        metadata_retry_parent=metadata_retry_parent,
        path_diagnostic_parent=path_diagnostic_parent,
        cache_protocol_repair_parent=cache_protocol_repair_parent,
    )
    updated = append_only(plan, jobs)
    if apply:
        for relative, raw in files.items():
            save_fixed(root / relative, raw)
        updated = validate_plan(updated, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue changed during preparation; retry latest snapshot")
        atomic_json(queue_path, updated)
    return {"applied": apply, "new_jobs": jobs, "proposed_files": len(files),
            "previous_jobs": len(plan["jobs"]), "resulting_jobs": len(updated["jobs"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=ROOT / QUEUE_PATH)
    parser.add_argument("--source-run", default=SOURCE_RUN)
    parser.add_argument("--apply", action="store_true")
    parents = parser.add_mutually_exclusive_group()
    parents.add_argument("--metadata-retry-parent", type=Path,
                         help="One separately named repair of the verified setup-only failure")
    parents.add_argument("--path-diagnostic-parent", type=Path,
                         help="One trace-only diagnosis; no numerical gate or budget changes")
    parents.add_argument("--cache-protocol-repair-parent", type=Path,
                         help="One source-pinned cache protocol repair; numerical gates unchanged")
    auditing = parser.add_mutually_exclusive_group()
    auditing.add_argument("--audit-run", type=Path, help="Validate only; do not write results.")
    auditing.add_argument("--analyze-run", type=Path, help="Validate and write analysis.json.")
    args = parser.parse_args()
    if ((args.audit_run or args.analyze_run)
            and (args.apply or args.metadata_retry_parent or args.path_diagnostic_parent
                 or args.cache_protocol_repair_parent)):
        parser.error("Audit/analysis cannot prepare a retry or append the queue")
    result = (audit_run(args.audit_run) if args.audit_run else
              audit_run(args.analyze_run, write_analysis=True) if args.analyze_run else
              prepare(args.queue, source_run=args.source_run, apply=args.apply,
                      metadata_retry_parent=args.metadata_retry_parent,
                      path_diagnostic_parent=args.path_diagnostic_parent,
                      cache_protocol_repair_parent=args.cache_protocol_repair_parent))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

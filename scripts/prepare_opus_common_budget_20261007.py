"""Pure four-model common-six ON8192 proposals and fail-closed FULL auditing."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import targeted_opus_common_budget_20261007 as science  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from scripts import recover_opus_behavior_family_audit_20261007 as recovery  # noqa: E402
from scripts.append_greedy_counterfactual_behavior_20261006 import toml_value  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

frozen, common, native = science.frozen, science.frozen.common, science.frozen.native
JOB_PATH = "experiments/jobs/targeted_opus_common_budget_20261007.py"
BUILDER_PATH = "scripts/prepare_opus_common_budget_20261007.py"
FROZEN_PATH = "experiments/jobs/targeted_reasoning_budget_followup.py"
FROZEN_SHA256 = "b469aa2680797a8f7bf0b3a4e165dea986047bc8cfe85b9006f5967ad91fed1e"
RECOVERY_PATH = "scripts/recover_opus_behavior_family_audit_20261007.py"
RECOVERY_SHA256 = "ebf152312e69e893defa3d9de4249ec8a9521ed3e0822c2f279c9d83fcfeb1dd"
MANIFEST_PATH = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
SOURCE_CLOSURE = (
    JOB_PATH,
    BUILDER_PATH,
    FROZEN_PATH,
    RECOVERY_PATH,
    recovery.JOB_PATH,
    recovery.BUILDER_PATH,
    recovery.DATASET_PATH,
    MANIFEST_PATH,
    "experiments/jobs/greedy_counterfactual_behavior.py",
    "experiments/jobs/greedy_structural_numeric_screen_v2.py",
    "experiments/jobs/cohort_reasoning_behavior.py",
    "experiments/jobs/sae_precision_bridge.py",
    "experiments/jobs/sae_type_intervention.py",
    "scripts/append_greedy_counterfactual_behavior_20261006.py",
    "scripts/append_greedy_prompt_budget_cross_20261006.py",
    "scripts/build_greedy_research_queue_20261006.py",
    "src/mindscopex_analysis/generation.py",
    "src/mindscopex_analysis/models.py",
    "src/mindscopex_analysis/cases.py",
    "src/mindscopex_analysis/generation_patching.py",
    "experiments/runners/config.py",
)
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "provenance_validation.json",
    "runtime.json",
    "model_proof.json",
    "baselines.json",
    "responses.json",
    "progress.json",
    "summary.json",
    "prompt_token_ids.json",
    "artifact_manifest.json",
)
PROOF_IDENTITY_FIELDS = (
    "model_id",
    "requested_revision",
    "actual_config_commit_metadata",
    "config_sha256",
    "verified_snapshot_shards",
    "native_consumed_files_attested",
    "head_dtype",
    "model_type",
    "model_class",
    "processor_class",
    "processor_requested_revision",
    "tokenizer_class",
    "tokenizer_pad_token_id",
    "tokenizer_eos_token_id",
    "chat_template_sha256",
    "model_eval",
    "parameters_frozen",
    "quantization_applied",
    "CPU_or_disk_offload",
    "transformers_version",
    "torch_version",
    "SAE_loaded",
)


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def verify_support(root=ROOT):
    root = Path(root)
    recovery.source_hashes(root)
    for path, expected in ((FROZEN_PATH, FROZEN_SHA256), (RECOVERY_PATH, RECOVERY_SHA256)):
        if common.digest((root / path).read_bytes()) != expected:
            raise ValueError("Pinned_common_budget_support_changed")


def select_common_cases(metadata, rows, evidence_by_case):
    """Select the predeclared six IDs, never based on fresh outcomes or mode repeats."""
    lookup = {case["case_id"]: case for case in metadata}
    row_lookup = {(row["case_id"], row["enable_thinking"]): row for row in rows}
    if len(lookup) != len(metadata) or len(row_lookup) != len(rows):
        raise ValueError("Unique_whole_source_inventory_required")
    result = []
    for case_id in science.CASE_IDS:
        case = lookup[case_id]
        off, on = row_lookup[(case_id, False)], row_lookup[(case_id, True)]
        # This is the source-derived family union, not a clean-correct filtering gate.
        if case["condition"] == "trap" and science.source_kind(on) != "truncated":
            raise ValueError("Predeclared_original_truncated_trap_family_required")
        result.append(
            {
                **case,
                "source_OFF64": off,
                "source_ON4096": on,
                "source_evidence": evidence_by_case[case_id],
            }
        )
    return result


def source_for_model(model_key, *, root=ROOT):
    root = Path(root).resolve()
    metadata, rows, evidence_by_case, proofs, configs = [], [], {}, [], []
    for chunk in (1, 2):
        job_id = f"targeted_20261007_opus_type_v1_{model_key}_c{chunk:02d}"
        receipt = recovery.load_recovery_receipt(job_id, root=root)
        run = root / receipt["original_run_path"]
        own_cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
        own_rows = json.loads((run / "artifacts/baselines.json").read_bytes())
        own_proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
        sidecar = root / recovery.OUTPUT_PATH / (run.name + ".json")
        evidence = {
            "run_dir": receipt["original_run_path"],
            "source_job_id": job_id,
            "archive_sha256": receipt["native_audit_result"]["archive_sha256"],
            "file_sha256": receipt["native_audit_result"]["file_sha256"],
            "source_recovery_receipt_sha256": common.digest(sidecar.read_bytes()),
            "original_state_sha256": receipt["source_hashes"]["original_state_sha256"],
            "original_workflow_status": "failed",
            "recovery_status": receipt["recovery_status"],
        }
        for case in own_cases:
            evidence_by_case[case["case_id"]] = evidence
        metadata.extend(own_cases)
        rows.extend(own_rows)
        proofs.append(own_proof)
        configs.append(config)
    for field in PROOF_IDENTITY_FIELDS:
        if not native.typed_equal(proofs[0].get(field), proofs[1].get(field)):
            raise ValueError("One_exact_source_model_package_regime_required")
    proof, config = proofs[0], configs[0]
    if not isinstance(proof.get("transformers_version"), str) or not isinstance(
        proof.get("torch_version"), str
    ):
        raise ValueError("Actual_source_Torch_Transformers_versions_required")
    manifest = json.loads((root / MANIFEST_PATH).read_bytes())["models"][config["model"]["id"]]
    return {
        "cases": select_common_cases(metadata, rows, evidence_by_case),
        "model_manifest": manifest,
        "source_model_revision": config["model"]["revision"],
        "source_model_proof": proof,
        "source_transformers_version": proof["transformers_version"],
        "source_torch_version": proof["torch_version"],
    }


def config_for(asset, path, raw):
    code = asset["source_code_sha256"]
    return {
        "run": {"name": asset["run_name"], "job": science.JOB},
        "model": {
            "id": asset["model_manifest"]["id"],
            "revision": asset["source_model_revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seed": 42,
            "enable_thinking": True,
            "max_new_tokens": 8192,
            "system_prompt": native.MAIN_SYSTEM,
            "use_cache": True,
            "max_retries": 0,
        },
        "probe": {"cohort_path": path, "source_budget": 4096, "followup_budget": 8192},
        "provenance": {
            "cohort_path": path,
            "cohort_sha256": common.digest(raw),
            "model_revision": asset["source_model_revision"],
            "model_config_sha256": asset["model_manifest"]["config_sha256"],
            "job_source_path": JOB_PATH,
            "job_source_sha256": code[JOB_PATH],
            "builder_source_path": BUILDER_PATH,
            "builder_source_sha256": code[BUILDER_PATH],
            "common_helper_source_path": recovery.JOB_PATH,
            "common_helper_source_sha256": code[recovery.JOB_PATH],
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def build_inputs(*, root=ROOT):
    """Return eight immutable proposed files and four jobs; no queue/GPU writes."""
    root = Path(root)
    verify_support(root)
    code = {path: common.digest((root / path).read_bytes()) for path in SOURCE_CLOSURE}
    files, jobs = {}, []
    for key in recovery.MODEL_IDS:
        source = source_for_model(key, root=root)
        name = science.PREFIX + key + "_v1"
        asset = {
            "schema_version": 1,
            "run_name": name,
            "evaluation_role": science.ROLE,
            **source,
            "source_loading_protocol": "targeted_common_immutable_snapshot",
            "source_dataset_sha256": recovery.DATASET_SHA256,
            "source_budget": 4096,
            "followup_budget": 8192,
            "source_results_modified": False,
            "combine_with_original45_accuracy_allowed": False,
            "new_OFF_generations": 0,
            "source_code_sha256": code,
            "selection_rule": (
                "predeclared_two_family_union_all_conditions_all4models_before_fresh_results"
            ),
            "interpretation_limit": science.LIMIT,
        }
        science.validate_asset(asset)
        raw = encoded(asset)
        asset_path = "experiments/assets/" + name + ".json"
        config_path = "experiments/configs/" + name + ".toml"
        config = config_for(asset, asset_path, raw)
        science.validate_config(config, asset)
        text = "".join(
            f"[{section}]\n"
            + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
            + "\n"
            for section, values in config.items()
        )
        if not native.typed_equal(tomllib.loads(text), config):
            raise ValueError("Exact_proposed_TOML_roundtrip_required")
        files.update({asset_path: raw, config_path: text.encode()})
        estimate = sum(2 * c["source_ON4096"]["elapsed_seconds"] for c in asset["cases"])
        entry = job(name, config_path, science.LIMIT, timeout=max(2400, int(estimate + 900)))
        entry.update(
            expected_generations=6,
            model_id=source["model_manifest"]["id"],
            dataset_sha256=common.digest(raw),
            max_attempts=1,
            min_remaining_seconds=max(900, int(estimate + 300)),
            outcome_conditioned_followup=True,
            common_case_ids=list(science.CASE_IDS),
            source_results_modified=False,
            combine_with_original45_accuracy_allowed=False,
            analysis=[
                {
                    "argv": [CPU_PYTHON, BUILDER_PATH, "--analyze-run", "{run_dir}"],
                    "timeout_seconds": 900,
                }
            ],
        )
        jobs.append(entry)
    for path, raw in files.items():
        if (root / path).exists() and (root / path).read_bytes() != raw:
            raise ValueError("Existing_common_budget_input_is_frozen")
    return (
        files,
        jobs,
        {
            "proposed_jobs": 4,
            "fresh_ON_generations": 24,
            "fresh_OFF_generations": 0,
            "GPU_calls": 0,
            "queue_writes": 0,
        },
    )


def load_inputs(config, *, root=ROOT):
    root = Path(root)
    verify_support(root)
    raw = (root / config["probe"]["cohort_path"]).read_bytes()
    asset = json.loads(raw)
    if common.digest(raw) != config["provenance"]["cohort_sha256"]:
        raise ValueError("Pinned_common_budget_cohort_changed")
    science.validate_asset(asset)
    science.validate_config(config, asset)
    if not native.typed_equal(config, config_for(asset, config["probe"]["cohort_path"], raw)):
        raise ValueError("Exact_frozen_common_budget_config_required")
    if set(asset.get("source_code_sha256", {})) != set(SOURCE_CLOSURE):
        raise ValueError("Whole_common_budget_source_closure_required")
    for path, expected in asset["source_code_sha256"].items():
        if common.digest((root / path).read_bytes()) != expected:
            raise ValueError("Frozen_common_budget_source_changed_" + path)
    return asset


def audit_row(row, case, state, prompt_map, model_id, manifest):
    old = case["source_ON4096"]
    ids, generated, eos = (
        row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
    )
    if (
        not native.typed_equal(ids, old["prompt_token_ids"])
        or not native.typed_equal(eos, old["eos_token_ids"])
        or not native.typed_equal(row.get("chat_template_messages"), old["chat_template_messages"])
        or row.get("multimodal_text_content") is not old["multimodal_text_content"]
        or row.get("model_id") != model_id
        or row.get("enable_thinking") is not True
        or type(row.get("seed")) is not int
        or row["seed"] != 42
        or type(row.get("generation_calls")) is not int
        or row["generation_calls"] != 1
        or type(row.get("max_retries")) is not int
        or row["max_retries"] != 0
        or row.get("generation_reused_noop") is not False
        or row.get("use_cache") is not True
        or type(row.get("first_head_input_capture_count")) is not int
        or row["first_head_input_capture_count"] != 1
        or not native.typed_equal(row.get("effective_generation_policy"), science.policy())
        or not isinstance(generated, list)
        or not generated
        or any(type(t) is not int for t in generated)
        or len(generated) > 8192
        or any(t in eos for t in generated[:-1])
        or prompt_map.get(case["case_id"]) != ids
    ):
        raise ValueError("Actual_once_native_source_prompt_policy_tokens_required")
    expected = {
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "primary_type": case["primary_type"],
        "semantic_group": case["semantic_group"],
        "split": case["split"],
        "condition": case["condition"],
        "family": case["primary_type"],
        "semantic_family": case["family"],
        "evaluation_role": science.ROLE,
        "source_condition": "ON4096_" + science.source_kind(old),
        "followup_condition": "ON8192",
        "source_output_tokens": len(old["generated_token_ids"]),
        "source_archive_sha256": case["source_evidence"]["archive_sha256"],
        "source_OFF_label": case["source_OFF64"]["answer_label"],
        "source_OFF_answer": case["source_OFF64"]["answer"],
        "source_OFF_reused_not_regenerated": True,
        "legacy_textual_thinking_fallback_used": False,
        "first_head_logits": old["first_head_logits"],
        "prefix_comparison": science.prefix_comparison(generated, old),
        "ended_with_eos": generated[-1] in eos,
    }
    for field, value in expected.items():
        if not native.typed_equal(row.get(field), value):
            raise ValueError("Actual_source_metadata_or_comparison_changed_" + field)
    decoded = row.get("decoded_generated_text")
    if not isinstance(decoded, str):
        raise ValueError("Actual_complete_decoded_sequence_required")
    synthetic = "<think>" not in decoded
    raw = "<think>\n" + decoded if synthetic else decoded
    reason, answer = frozen.split_qwen_thinking(raw)
    lure = frozen.LureCase(
        case["case_id"],
        case["primary_type"],
        case["prompt"],
        case["correct_answer"],
        case["lure_answer"],
    )
    elapsed, reasoning_tokens = row.get("elapsed_seconds"), row.get("reasoning_tokens")
    if (
        type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed < 0
        or type(reasoning_tokens) is not int
        or not 0 <= reasoning_tokens <= len(generated)
        or row.get("thinking_open_tag_synthesized_from_prompt") is not synthetic
    ):
        raise ValueError("Actual_timing_reasoning_and_decode_protocol_required")
    response = frozen.QwenTextResponse(
        model_id=model_id,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=True,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=frozen.classify_lure_answer(answer, lure),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=elapsed,
        seed=42,
        hit_max_tokens=len(generated) >= 8192 and generated[-1] not in eos,
        reasoning_tokens=reasoning_tokens,
    )
    for field, value in json.loads(json.dumps(frozen.numeric_behavior_row(response))).items():
        if not native.typed_equal(row.get(field), value):
            raise ValueError("Whole_fresh_answer_recount_mismatch_" + field)
    if (
        row.get("followup_outcome") != science.followup_outcome(row)
        or not native.typed_equal(row.get("label_comparison"), science.label_comparison(row, old))
        or not torch.is_tensor(state)
        or state.dtype != torch.bfloat16
        or state.shape != (manifest["hidden_size"],)
        or not bool(torch.isfinite(state).all())
        or frozen.tensor_digest(state) != row.get("first_head_input_sha256")
        or frozen.tensor_digest(state) != old["first_head_input_sha256"]
    ):
        raise ValueError("Actual_native_head_or_noncomparable_outcome_guard_failed")


def audit_run(run_dir, *, root=ROOT):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset = load_inputs(config, root=root)
    cases = asset["cases"]
    values, hashes, receipt = verified_files(run, REQUIRED)
    rows, model_id = values["baselines.json"], config["model"]["id"]
    model_key = next(k for k, v in recovery.MODEL_IDS.items() if v == model_id)
    original = source_for_model(model_key, root=root)
    if not native.typed_equal({key: asset[key] for key in original}, original):
        raise ValueError("Exact_recovered_original_OFF_ON_evidence_changed")
    validate_provenance_assets(config, root)
    for filename, expected in (
        ("cohort.json", asset),
        ("config_snapshot.json", config),
        ("case_metadata.json", cases),
        ("responses.json", []),
    ):
        if not native.typed_equal(values[filename], expected):
            raise ValueError("Whole_new_config_and_original_source_snapshot_required")
    remote = values["artifact_manifest.json"]
    if (
        remote.get("run_name") != config["run"]["name"]
        or remote.get("job") != science.JOB
        or remote.get("remote_run_dir") != "/content/mindscopex_artifacts/" + config["run"]["name"]
        or len(rows) != 6
        or receipt.get("baseline_rows") != 6
        or receipt.get("intervention_rows") != 0
    ):
        raise ValueError("Exact_remote_identity_and_six_fresh_ON_only_generations_required")
    proof = values["model_proof.json"]
    for field in PROOF_IDENTITY_FIELDS:
        if not native.typed_equal(proof.get(field), asset["source_model_proof"].get(field)):
            raise ValueError("Exact_native_source_model_and_package_identity_changed_" + field)
    runtime = {
        "source_model_id": model_id,
        "source_model_revision": config["model"]["revision"],
        "source_transformers_version": asset["source_transformers_version"],
        "source_torch_version": asset["source_torch_version"],
        "policy": science.policy(),
        "source_results_modified": False,
        "same_message_and_prefix_check_before_generation": True,
        "evaluation_role": science.ROLE,
        "actual_source_length_output_comparison_required": True,
        "completed_sources_require_whole_output_match": True,
        "new_OFF_generations": 0,
    }
    if not native.typed_equal(values["runtime.json"], runtime):
        raise ValueError("Exact_common_six_budget_runtime_required")
    uploaded_files = {**asset["source_code_sha256"]}
    uploaded_files[config["probe"]["cohort_path"]] = common.digest(
        (root / config["probe"]["cohort_path"]).read_bytes()
    )
    uploaded_files[f"experiments/configs/{config['run']['name']}.toml"] = common.digest(
        (run / "config.toml").read_bytes()
    )
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if uploaded.testzip() is not None or len(uploaded.namelist()) != len(
            set(uploaded.namelist())
        ):
            raise ValueError("Actual_source_archive_invalid")
        for path, expected_hash in uploaded_files.items():
            if (
                uploaded.namelist().count(path) != 1
                or common.digest(uploaded.read(path)) != expected_hash
            ):
                raise ValueError("Whole_uploaded_source_code_config_and_asset_required")
    frozen.startup.validate_startup_receipt(values["startup_validation.json"])
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    lookup = {case["case_id"]: case for case in cases}
    ids = [row.get("case_id") for row in rows]
    if (
        len(set(ids)) != 6
        or set(ids) != set(science.CASE_IDS)
        or set(states) != set(ids)
        or set(values["prompt_token_ids.json"]) != set(ids)
    ):
        raise ValueError("Whole_common_six_actual_token_and_prefill_inventory_required")
    for row in rows:
        audit_row(
            row,
            lookup[row["case_id"]],
            states[row["case_id"]],
            values["prompt_token_ids.json"],
            model_id,
            asset["model_manifest"],
        )
    expected_summary = science.summary(rows, cases, True)
    if not native.typed_equal(values["summary.json"], expected_summary):
        raise ValueError("Whole_common_six_summary_recount_required")
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("complete") is not True
        or progress.get("failed") is not False
        or any(
            not native.typed_equal(progress.get(k), 6)
            for k in ("completed", "total", "n_baselines")
        )
    ):
        raise ValueError("Actual_six_complete_ON_generations_required")
    marker = "DONE targeted reasoning budget followup: 6 separate ON8192 generations"
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Remote_frozen_followup_completion_marker_required")
    return {
        "status": "verified_complete_Opus_common_six_separate_ON8192",
        "run_name": config["run"]["name"],
        "model_id": model_id,
        "source_dataset_sha256": recovery.DATASET_SHA256,
        "summary": expected_summary,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "counts": {"cases": 6, "baselines": 6, "interventions": 0},
        "signals": expected_summary["outcomes"],
        "new_OFF_generations": 0,
        "source_results_modified": False,
        "combine_with_original45_accuracy_allowed": False,
        "original_failed_states_preserved": True,
        "prefix_mismatches_are_noncomparable": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit-run", type=Path)
    group.add_argument("--analyze-run", type=Path)
    args = parser.parse_args()
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run)
        if args.analyze_run:
            atomic_json(args.analyze_run / "analysis.json", result)
    else:
        files, jobs, status = build_inputs()
        result = {
            **status,
            "jobs": jobs,
            "proposed_files": {
                path: {"bytes": len(raw), "sha256": common.digest(raw)}
                for path, raw in files.items()
            },
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

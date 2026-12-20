"""Audit original FULL evidence, then propose only qualified ON8192 follow-ups."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as startup  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as common  # noqa: E402
from experiments.jobs import targeted_reasoning_budget_followup as probe  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.runners.overnight_research import atomic_json  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts.append_greedy_counterfactual_behavior_20261006 import toml_value  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import verified_files  # noqa: E402
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

JOB_PATH = "experiments/jobs/targeted_reasoning_budget_followup.py"
BUILDER_PATH = "scripts/append_targeted_reasoning_budget_followup_20261007.py"
COMMON_PATH = "experiments/jobs/targeted_multimodel_behavior_v2.py"
MANIFEST_PATH = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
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


def encoded(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


def audited_source(run_dir, root=ROOT):
    """No queue/state mutation; unknown legacy27B cannot be silently repinned."""
    root, run = Path(root).resolve(), Path(run_dir)
    run = (run if run.is_absolute() else root / run).resolve()
    relative_run = run.relative_to(root).as_posix()
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    source_job = config["run"]["job"]
    if config["model"]["id"] == common.MODELS["27B"] and not config["model"].get("revision"):
        return {
            "status": "deferred_unpinned_27B_without_actual_same_checkpoint_bridge",
            "run_dir": str(run),
            "eligible_cases": [],
        }
    if source_job == "greedy_structural_numeric_screen_v2":
        from scripts import append_greedy_structural_numeric_screen_v2_20261006 as source

        audit = source.audit_run(run, root=root)
        protocol = "legacy_9B_verified_native_5_18"
    elif source_job == "targeted_multimodel_behavior":
        from scripts import append_targeted_multimodel_behavior_20261007 as source

        audit = source.audit_run(run, root=root)
        protocol = "targeted_common_immutable_snapshot"
    elif source_job == "targeted_multimodel_behavior_v2":
        from scripts import append_targeted_multimodel_behavior_v2_20261007 as source

        audit = source.audit_run(run, root=root)
        protocol = "targeted_common_immutable_snapshot"
    else:
        raise ValueError("Unsupported_source_followup_protocol")
    proof = json.loads((run / "artifacts/model_proof.json").read_bytes())
    rows = json.loads((run / "artifacts/baselines.json").read_bytes())
    cases = json.loads((run / "artifacts/case_metadata.json").read_bytes())
    model_id = config["model"]["id"]
    revision = config["model"].get("revision")
    manifest = json.loads((root / MANIFEST_PATH).read_bytes())["models"][model_id]
    if (
        revision != manifest["revision"]
        or proof.get("head_dtype") != "torch.bfloat16"
        or not isinstance(proof.get("transformers_version"), str)
    ):
        raise ValueError("Source_immutable_revision_native_BF16_package_identity_required")
    evidence = {
        "run_dir": relative_run,
        "source_job": source_job,
        "archive_sha256": audit["archive_sha256"],
        "file_sha256": audit["file_sha256"],
        "config_sha256": common.digest((run / "config.toml").read_bytes()),
        "source_zip_sha256": common.digest((run / "source.zip").read_bytes()),
    }
    return {
        "status": "verified_FULL_source",
        "run_dir": str(run),
        "cases": cases,
        "rows": rows,
        "source_evidence": evidence,
        "model_manifest": manifest,
        "source_model_revision": revision,
        "source_loading_protocol": protocol,
        "source_transformers_version": proof["transformers_version"],
        "source_torch_version": proof.get("torch_version"),
    }


def qualified_cases(source):
    if source["status"] != "verified_FULL_source":
        return []
    rows = {(r["case_id"], r["enable_thinking"]): r for r in source["rows"]}
    pairs = {}
    for case in source["cases"]:
        if case.get("split") == "discovery" and case.get("condition") in ("trap", "clean"):
            pairs.setdefault(case["pair_id"], {})[case["condition"]] = case
    result = []
    for pair in pairs.values():
        if set(pair) != {"trap", "clean"}:
            continue
        trap, clean = pair["trap"], pair["clean"]
        off, control, on = (
            rows.get((trap["case_id"], False)),
            rows.get((clean["case_id"], False)),
            rows.get((trap["case_id"], True)),
        )
        if (
            not all((off, control, on))
            or off["valid_complete_answer"] is not True
            or off["answer_label"] not in ("lure", "other")
            or control["valid_complete_answer"] is not True
            or control["answer_label"] != "correct"
            or on["hit_max_tokens"] is not True
            or on["answer_label"] != "truncated"
        ):
            continue
        result.append(
            {
                **trap,
                "source_trap_OFF64": off,
                "source_clean_OFF64": control,
                "source_trap_ON4096": on,
                "source_evidence": source["source_evidence"],
            }
        )
    return result


def build_inputs(source_runs, *, root=ROOT, source_reader=audited_source):
    root = Path(root)
    groups, reports, seen = defaultdict(list), [], set()
    for run in source_runs:
        source = source_reader(run, root=root)
        selected = qualified_cases(source)
        reports.append(
            {
                "run_dir": str(run),
                "status": source["status"],
                "qualified_truncated_discovery_cases": len(selected),
            }
        )
        if not selected:
            continue
        key = (
            source["model_manifest"]["id"],
            source["source_model_revision"],
            source["source_loading_protocol"],
            source["source_transformers_version"],
            source.get("source_torch_version"),
        )
        for case in selected:
            identity = key + (case["case_id"], common.digest(case["prompt"].encode()))
            if identity not in seen:
                groups[key].append((case, source))
                seen.add(identity)
    files, jobs = {}, []
    for key, selected in groups.items():
        model_id, revision, protocol, tf_version, torch_version = key
        tag = next(k for k, v in common.MODELS.items() if v == model_id).lower().replace("-", "")
        for start in range(0, len(selected), probe.MAX_CASES):
            part = selected[start : start + probe.MAX_CASES]
            cases = [item[0] for item in part]
            if len({c["case_id"] for c in cases}) != len(cases):
                raise ValueError("Conflicting_source_case_IDs_cannot_be_pooled")
            asset = {
                "schema_version": 1,
                "evaluation_role": "truncation_conditioned_candidate_followup",
                "model_manifest": part[0][1]["model_manifest"],
                "source_model_revision": revision,
                "source_loading_protocol": protocol,
                "source_transformers_version": tf_version,
                "source_torch_version": torch_version,
                "source_budget": 4096,
                "followup_budget": 8192,
                "cases": cases,
                "source_results_modified": False,
                "combine_with_full96_accuracy_allowed": False,
                "interpretation_limit": probe.LIMIT,
            }
            probe.validate_asset(asset)
            raw = encoded(asset)
            suffix = common.digest(raw)[:12]
            name = f"targeted_20261007_on8192_{tag}_{suffix}"
            asset_path = "experiments/assets/" + name + ".json"
            config_path = "experiments/configs/" + name + ".toml"
            files[asset_path] = raw
            config = {
                "run": {"name": name, "job": probe.JOB},
                "model": {
                    "id": model_id,
                    "revision": revision,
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
                "probe": {
                    "cohort_path": asset_path,
                    "source_budget": 4096,
                    "followup_budget": 8192,
                },
                "provenance": {
                    "cohort_path": asset_path,
                    "cohort_sha256": common.digest(raw),
                    "model_revision": revision,
                    "model_config_sha256": asset["model_manifest"]["config_sha256"],
                    "job_source_path": JOB_PATH,
                    "job_source_sha256": common.digest((root / JOB_PATH).read_bytes()),
                    "builder_source_path": BUILDER_PATH,
                    "builder_source_sha256": common.digest((root / BUILDER_PATH).read_bytes()),
                    "common_helper_source_path": COMMON_PATH,
                    "common_helper_source_sha256": common.digest((root / COMMON_PATH).read_bytes()),
                },
                "colab": {"gpu": "G4"},
                "remote": {
                    "source": "archive",
                    "repo_dir": "/content/mindscopex_analysis",
                    "output_root": "/content/mindscopex_artifacts",
                },
            }
            text = (
                "# Separate outcome-conditioned ON8192 follow-up; original4096 unchanged.\n"
                + "".join(
                    f"[{section}]\n"
                    + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
                    + "\n"
                    for section, values in config.items()
                )
            )
            assert native.typed_equal(tomllib.loads(text), config)
            files[config_path] = text.encode()
            entry = job(name, config_path, probe.LIMIT, timeout=10800)
            entry.update(
                expected_generations=len(cases),
                source_budget=4096,
                followup_budget=8192,
                outcome_conditioned_followup=True,
                max_attempts=1,
                source_results_modified=False,
                combine_with_full96_accuracy_allowed=False,
                analysis=[
                    {
                        "argv": [CPU_PYTHON, BUILDER_PATH, option, "{run_dir}"],
                        "timeout_seconds": 900,
                    }
                    for option in ("--audit-run", "--analyze-run")
                ],
            )
            jobs.append(entry)
    for path, raw in files.items():
        if (root / path).exists() and (root / path).read_bytes() != raw:
            raise ValueError("Same_name_followup_input_is_frozen")
    return files, jobs, reports


def audit_run(run_dir, root=ROOT):
    root, run = Path(root), Path(run_dir)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verified_files(run, REQUIRED)
    cohort, rows = values["cohort.json"], values["baselines.json"]
    cases = probe.validate_asset(cohort)
    probe.validate_config(config, cohort)
    provenance = config["provenance"]
    asset_raw = (root / config["probe"]["cohort_path"]).read_bytes()
    if common.digest(asset_raw) != provenance["cohort_sha256"] or json.loads(asset_raw) != cohort:
        raise ValueError("Frozen_original4096_source_rows_changed")
    if (
        config["run"]["job"] != probe.JOB
        or values["config_snapshot.json"] != config
        or values["case_metadata.json"] != cases
        or values["responses.json"] != []
        or len(rows) != len(cases)
        or receipt.get("baseline_rows") != len(cases)
        or receipt.get("intervention_rows") != 0
    ):
        raise ValueError("Complete_separate_once_per_case_ON8192_matrix_required")
    remote = values["artifact_manifest.json"]
    if (
        remote.get("run_name") != config["run"]["name"]
        or remote.get("job") != probe.JOB
        or remote.get("remote_run_dir") != "/content/mindscopex_artifacts/" + config["run"]["name"]
    ):
        raise ValueError("Exact_followup_remote_run_identity_required")
    proof = values["model_proof.json"]
    manifest = cohort["model_manifest"]
    if cohort["source_loading_protocol"] == "legacy_9B_verified_native_5_18":
        native.validate_model_proof(proof)
    else:
        if (
            proof.get("model_id") != manifest["id"]
            or proof.get("requested_revision") != manifest["revision"]
            or proof.get("config_sha256") != manifest["config_sha256"]
            or proof.get("verified_snapshot_shards") != manifest["shards"]
            or proof.get("head_dtype") != "torch.bfloat16"
            or proof.get("quantization_applied") is not False
            or proof.get("parameters_frozen") is not True
            or proof.get("model_eval") is not True
            or proof.get("SAE_loaded") is not False
        ):
            raise ValueError("Pinned_original_native_model_proof_required")
    if proof.get("transformers_version") != cohort["source_transformers_version"]:
        raise ValueError("Original_package_version_proof_required")
    expected_runtime = {
        "source_model_id": config["model"]["id"],
        "source_model_revision": config["model"]["revision"],
        "source_transformers_version": cohort["source_transformers_version"],
        "source_torch_version": cohort.get("source_torch_version"),
        "policy": probe.policy(),
        "source_results_modified": False,
        "same_message_and_prefix_check_before_generation": True,
        "full4096_generated_prefix_comparison_required": True,
    }
    if not native.typed_equal(values["runtime.json"], expected_runtime):
        raise ValueError("Separate_followup_runtime_protocol_changed")
    source_configs = {
        config["probe"]["cohort_path"]: asset_raw,
        "experiments/configs/" + config["run"]["name"] + ".toml": (
            run / "config.toml"
        ).read_bytes(),
    }
    for label in ("job_source", "builder_source", "common_helper_source"):
        raw = (root / provenance[label + "_path"]).read_bytes()
        if common.digest(raw) != provenance[label + "_sha256"]:
            raise ValueError("Frozen_followup_source_changed")
        source_configs[provenance[label + "_path"]] = raw
    with zipfile.ZipFile(run / "source.zip") as source:
        if source.testzip() is not None or len(set(source.namelist())) != len(source.namelist()):
            raise ValueError("Actual_source_archive_invalid")
        if any(source.read(p) != raw for p, raw in source_configs.items()):
            raise ValueError("Actual_uploaded_original_rows_or_followup_source_changed")
    # Verify original FULL evidence again; a selected snapshot is not sufficient by itself.
    cache = {}
    for case in cases:
        original = case["source_evidence"]
        path = original["run_dir"]
        if path not in cache:
            cache[path] = audited_source(path, root=root)
        audited = cache[path]
        if audited["status"] != "verified_FULL_source" or audited["source_evidence"] != original:
            raise ValueError("Original_FULL_source_identity_changed")
        selected = {c["case_id"]: c for c in qualified_cases(audited)}
        if selected.get(case["case_id"]) != case:
            raise ValueError("Original_qualified_source_rows_changed")
    startup.validate_startup_receipt(values["startup_validation.json"])
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    lookup = {c["case_id"]: c for c in cases}
    keys = [r.get("case_id") for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(lookup) or set(states) != set(lookup):
        raise ValueError("Duplicate_or_missing_followup_case_rows")
    for row in rows:
        case = lookup[row["case_id"]]
        old = case["source_trap_ON4096"]
        ids, generated, eos = (
            row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
        )
        if (
            ids != old["prompt_token_ids"]
            or eos != old["eos_token_ids"]
            or row.get("chat_template_messages") != old["chat_template_messages"]
            or row.get("model_id") != cohort["model_manifest"]["id"]
            or type(row.get("enable_thinking")) is not bool
            or not row["enable_thinking"]
            or row.get("generation_calls") != 1
            or row.get("max_retries") != 0
            or row.get("effective_generation_policy") != probe.policy()
            or not isinstance(generated, list)
            or not generated
            or any(type(t) is not int for t in generated)
            or len(generated) > 8192
            or any(t in eos for t in generated[:-1])
        ):
            raise ValueError("Actual_original_prompt_policy_and_tokens_required")
        if row.get("prefix_comparison") != probe.prefix_comparison(generated, old):
            raise ValueError("Exact_first4096_prefix_recount_mismatch")
        if (
            row.get("source_archive_sha256") != case["source_evidence"]["archive_sha256"]
            or row.get("source_OFF_label") != case["source_trap_OFF64"]["answer_label"]
            or row.get("source_condition") != "ON4096_truncated"
            or row.get("followup_condition") != "ON8192"
            or row.get("source_output_tokens") != 4096
        ):
            raise ValueError("Separate_condition_or_original_source_record_changed")
        if values["prompt_token_ids.json"].get(case["case_id"]) != ids:
            raise ValueError("Native_prefix_inventory_mismatch")
        decoded = row.get("decoded_generated_text")
        if not isinstance(decoded, str):
            raise ValueError("Actual_followup_decode_required")
        raw = "<think>\n" + decoded if "<think>" not in decoded else decoded
        reason, answer = split_qwen_thinking(raw)
        lure_case = LureCase(
            case["case_id"],
            case["primary_type"],
            case["prompt"],
            case["correct_answer"],
            case["lure_answer"],
        )
        response = QwenTextResponse(
            model_id=cohort["model_manifest"]["id"],
            case_id=case["case_id"],
            family=case["primary_type"],
            enable_thinking=True,
            prompt=case["prompt"],
            correct_answer=case["correct_answer"],
            lure_answer=case["lure_answer"],
            raw_text=raw,
            thinking=reason,
            answer=answer,
            answer_label=classify_lure_answer(answer, lure_case),
            input_tokens=len(ids),
            output_tokens=len(generated),
            elapsed_seconds=row.get("elapsed_seconds"),
            seed=42,
            hit_max_tokens=len(generated) >= 8192 and generated[-1] not in eos,
            reasoning_tokens=row.get("reasoning_tokens"),
        )
        if (
            type(response.elapsed_seconds) not in (int, float)
            or not math.isfinite(response.elapsed_seconds)
            or response.elapsed_seconds < 0
            or type(response.reasoning_tokens) is not int
            or not 0 <= response.reasoning_tokens <= len(generated)
        ):
            raise ValueError("Actual_followup_timing_and_reasoning_count_required")
        score = json.loads(json.dumps(numeric_behavior_row(response)))
        if any(not native.typed_equal(row.get(k), v) for k, v in score.items()):
            raise ValueError("Separate_ON8192_final_answer_recount_mismatch")
        if row.get("followup_outcome") != probe.followup_outcome(row):
            raise ValueError("Prefix_invalid_cannot_be_counted_as_recovery")
        vector = states[case["case_id"]]
        if (
            not torch.is_tensor(vector)
            or vector.dtype != torch.bfloat16
            or vector.shape != (manifest["hidden_size"],)
            or not bool(torch.isfinite(vector).all())
            or tensor_digest(vector) != row.get("first_head_input_sha256")
        ):
            raise ValueError("Actual_first_head_prefill_SHA_required")
        if (
            old.get("first_head_input_sha256") is not None
            and tensor_digest(vector) != old["first_head_input_sha256"]
        ):
            raise ValueError("Original_first_head_prefill_mismatch")
    expected = probe.summary(rows, cases, True)
    if not native.typed_equal(values["summary.json"], expected):
        raise ValueError("Separate_followup_summary_recount_mismatch")
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("complete") is not True
        or progress.get("failed") is not False
        or progress.get("completed") != len(cases)
        or progress.get("total") != len(cases)
    ):
        raise ValueError("Complete_followup_progress_required")
    marker = f"DONE targeted reasoning budget followup: {len(rows)} separate ON8192 generations"
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Original_followup_DONE_required")
    return {
        "status": "verified_complete_separate_ON8192_followup",
        "run_name": config["run"]["name"],
        "summary": expected,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "source_results_modified": False,
        "combine_with_full96_accuracy_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", action="append", default=[])
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run)
        if args.analyze_run:
            result["signals"] = result["summary"]["outcomes"]
            atomic_json(Path(args.analyze_run) / "analysis.json", result)
    else:
        files, jobs, reports = build_inputs(args.source_run)
        result = {
            "applied": False,
            "new_jobs": jobs,
            "source_reports": reports,
            "proposed_files": {
                p: {"bytes": len(raw), "sha256": common.digest(raw)} for p, raw in files.items()
            },
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

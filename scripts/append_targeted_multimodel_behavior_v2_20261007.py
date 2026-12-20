"""Pure common-dataset model comparison proposal and fail-closed FULL audit."""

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

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as startup  # noqa: E402
from experiments.jobs import targeted_multimodel_behavior_v2 as probe  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_precision_bridge import tensor_digest  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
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

JOB_PATH = "experiments/jobs/targeted_multimodel_behavior_v2.py"
BUILDER_PATH = "scripts/append_targeted_multimodel_behavior_v2_20261007.py"
MANIFEST_PATH = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
STRUCTURAL_ASSET = "experiments/assets/greedy_20261006_structural_numeric_screen_v1.json"
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "model_manifest.json",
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


def run_name(dataset_key, model_key, chunk):
    if not dataset_key.replace("_", "").isalnum() or model_key not in probe.MODELS:
        raise ValueError("Safe_dataset_and_approved_model_key_required")
    return f"targeted_20261007_{dataset_key}_{model_key.lower().replace('-', '')}_c{chunk:02}"


def build_inputs(
    dataset_path=STRUCTURAL_ASSET,
    *,
    dataset_key="structural96",
    model_keys=("2B", "35B-A3B"),
    root=ROOT,
    chunks=None,
):
    root = Path(root)
    raw = (root / dataset_path).read_bytes()
    asset = json.loads(raw)
    cases = probe.cases_from_asset(asset)
    manifests_raw = (root / MANIFEST_PATH).read_bytes()
    manifests = json.loads(manifests_raw)["models"]
    n_chunks = math.ceil(len(cases) / probe.CHUNK_SIZE)
    selected = tuple(range(1, n_chunks + 1)) if chunks is None else tuple(chunks)
    if len(set(selected)) != len(selected) or not selected:
        raise ValueError("Unique_nonempty_chunks_required")
    files, jobs = {}, []
    # Interleave model sizes so a larger checkpoint never starves the smaller one.
    for chunk in selected:
        own = probe.chunk_cases(asset, chunk)
        for key in model_keys:
            model_id = probe.MODELS[key]
            manifest = manifests[model_id]
            name = run_name(dataset_key, key, chunk)
            path = "experiments/configs/" + name + ".toml"
            config = {
                "run": {"name": name, "job": probe.JOB},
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
                    "thinking_modes": [False, True],
                    "system_prompt": probe.SYSTEM,
                    "non_thinking_max_new_tokens": 64,
                    "thinking_max_new_tokens": 4096,
                    "max_retries": 0,
                    "use_cache": True,
                },
                "probe": {
                    "cohort_path": dataset_path,
                    "chunk": chunk,
                    "global_case_count": len(cases),
                    "chunk_case_count": len(own),
                    "runtime_suffix": probe.SUFFIX,
                    "capture_residual_layers": [47, 55, 63] if key == "27B" else [],
                },
                "provenance": {
                    "cohort_path": dataset_path,
                    "cohort_sha256": probe.digest(raw),
                    "model_manifest_path": MANIFEST_PATH,
                    "model_manifest_sha256": probe.digest(manifests_raw),
                    "model_revision": manifest["revision"],
                    "model_config_sha256": manifest["config_sha256"],
                    "job_source_path": JOB_PATH,
                    "job_source_sha256": probe.digest((root / JOB_PATH).read_bytes()),
                    "builder_source_path": BUILDER_PATH,
                    "builder_source_sha256": probe.digest((root / BUILDER_PATH).read_bytes()),
                    "feature_selection_allowed": False,
                    "independent_final_test": False,
                },
                "colab": {"gpu": "G4"},
                "remote": {
                    "source": "archive",
                    "repo_dir": "/content/mindscopex_analysis",
                    "output_root": "/content/mindscopex_artifacts",
                },
            }
            probe.config_contract(config, asset)
            text = "# Frozen common-dataset, one native generation per input/mode.\n" + "".join(
                f"[{section}]\n"
                + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
                + "\n"
                for section, values in config.items()
            )
            assert native.typed_equal(tomllib.loads(text), config)
            files[path] = text.encode()
            entry = job(name, path, probe.LIMIT, timeout=10800)
            entry.update(
                expected_generations=2 * len(own),
                expected_unique_cases=len(own),
                model_id=model_id,
                dataset_sha256=probe.digest(raw),
                max_attempts=1,
                feature_selection_allowed=False,
                independent_final_test=False,
                analysis=[
                    {
                        "argv": [CPU_PYTHON, BUILDER_PATH, option, "{run_dir}"],
                        "timeout_seconds": 600,
                    }
                    for option in ("--audit-run", "--analyze-run")
                ],
            )
            jobs.append(entry)
    for path, value in files.items():
        if (root / path).exists() and (root / path).read_bytes() != value:
            raise ValueError("Existing_same_name_config_is_frozen")
    return files, jobs


def audit_row(row, case, config, captured, prompt_map):
    if not isinstance(row, dict) or any(
        not native.typed_equal(row.get(k), v) for k, v in case.items()
    ):
        raise ValueError("Frozen_case_metadata_mismatch")
    thinking = row.get("enable_thinking")
    if type(thinking) is not bool or type(row.get("seed")) is not int or row["seed"] != 42:
        raise ValueError("Exact_mode_seed_required")
    if (
        row.get("model_id") != config["model"]["id"]
        or row.get("generation_calls") != 1
        or row.get("legacy_textual_thinking_fallback_used") is not False
        or row.get("generation_reused_noop") is not False
        or row.get("max_retries") != 0
        or not native.typed_equal(row.get("effective_generation_policy"), native.policy(thinking))
    ):
        raise ValueError("Actual_generation_policy_mismatch")
    ids, generated, eos = (
        row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
    )
    if (
        not all(
            isinstance(v, list) and v and all(type(t) is int for t in v)
            for v in (ids, generated, eos)
        )
        or len(set(eos)) != len(eos)
        or len(generated) > native.policy(thinking)["max_new_tokens"]
        or any(t in eos for t in generated[:-1])
    ):
        raise ValueError("Actual_token_inventory_mismatch")
    key = case["case_id"] + ("::ON" if thinking else "::OFF")
    if prompt_map.get(key) != ids:
        raise ValueError("Actual_native_prefix_mismatch")
    multimodal = row.get("multimodal_text_content")
    if type(multimodal) is not bool:
        raise ValueError("Native_content_type_required")
    messages = [
        {"role": role, "content": [{"type": "text", "text": text}] if multimodal else text}
        for role, text in (("system", probe.SYSTEM), ("user", case["prompt"]))
    ]
    if not native.typed_equal(row.get("chat_template_messages"), messages):
        raise ValueError("Native_prompt_messages_mismatch")
    decoded = row.get("decoded_generated_text")
    if not isinstance(decoded, str):
        raise ValueError("Decoded_actual_generation_required")
    synthetic = thinking and "<think>" not in decoded
    raw = "<think>\n" + decoded if synthetic else decoded
    reason, answer = split_qwen_thinking(raw)
    ended = generated[-1] in eos
    case_object = LureCase(
        case["case_id"],
        case["primary_type"],
        case["prompt"],
        case["correct_answer"],
        case["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=config["model"]["id"],
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(answer, case_object),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=row.get("elapsed_seconds"),
        seed=42,
        hit_max_tokens=len(generated) >= native.policy(thinking)["max_new_tokens"] and not ended,
        reasoning_tokens=row.get("reasoning_tokens"),
    )
    if (
        type(response.elapsed_seconds) not in (int, float)
        or not math.isfinite(response.elapsed_seconds)
        or response.elapsed_seconds < 0
        or type(response.reasoning_tokens) is not int
        or not 0 <= response.reasoning_tokens <= len(generated)
        or not thinking
        and response.reasoning_tokens != 0
    ):
        raise ValueError("Actual_timing_or_reasoning_count_mismatch")
    score = json.loads(json.dumps(numeric_behavior_row(response)))
    if any(not native.typed_equal(row.get(k), v) for k, v in score.items()):
        raise ValueError("Whole_answer_scoring_recount_mismatch")
    observed = score["valid_complete_answer"] and score["answer_label"] == "lure"
    label = "hypothesized_foil" if observed else score["answer_label"]
    if (
        row.get("behavior_label") != label
        or row.get("hypothesized_foil_observed_this_run") is not observed
        or row.get("ended_with_eos") is not ended
        or row.get("thinking_open_tag_synthesized_from_prompt") is not synthetic
    ):
        raise ValueError("Typed_behavior_or_EOS_label_mismatch")
    if not isinstance(captured, dict) or set(captured) != {"head_input", "residuals"}:
        raise ValueError("Exact_actual_prefill_inventory_required")
    vector = captured["head_input"]
    if (
        not torch.is_tensor(vector)
        or vector.dtype != torch.bfloat16
        or vector.ndim != 1
        or not bool(torch.isfinite(vector).all())
        or row.get("first_head_input_capture_count") != 1
        or tensor_digest(vector) != row.get("first_head_input_sha256")
    ):
        raise ValueError("Actual_first_head_prefill_SHA_mismatch")
    layers = [] if thinking else config["probe"]["capture_residual_layers"]
    if set(captured["residuals"]) != set(layers) or row.get("captured_residual_layers") != layers:
        raise ValueError("Model_specific_residual_inventory_mismatch")
    hashes = {}
    for layer, state in captured["residuals"].items():
        if (
            not torch.is_tensor(state)
            or state.dtype != torch.bfloat16
            or state.shape != vector.shape
            or not bool(torch.isfinite(state).all())
        ):
            raise ValueError("Native_residual_state_mismatch")
        hashes[str(layer)] = tensor_digest(state)
    if row.get("residual_sha256") != hashes:
        raise ValueError("Actual_residual_SHA_mismatch")
    logits = row.get("first_head_logits")
    if (
        not isinstance(logits, dict)
        or logits.get("capture_count") != 1
        or logits.get("head_logits_dtype") != "torch.bfloat16"
        or any(
            type(logits.get(k)) not in (int, float) or not math.isfinite(logits[k])
            for k in ("correct_first_logit", "lure_first_logit", "global_max_logit")
        )
        or logits.get("lure_minus_correct_first_logit")
        != logits["lure_first_logit"] - logits["correct_first_logit"]
    ):
        raise ValueError("Actual_first_head_logits_required")


def audit_run(run_dir, root=ROOT):
    root, run = Path(root), Path(run_dir)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    values, hashes, receipt = verified_files(run, REQUIRED)
    remote_manifest = values["artifact_manifest.json"]
    if (
        remote_manifest.get("run_name") != config["run"]["name"]
        or remote_manifest.get("job") != probe.JOB
        or remote_manifest.get("remote_run_dir")
        != "/content/mindscopex_artifacts/" + config["run"]["name"]
    ):
        raise ValueError("Exact_remote_run_identity_required")
    asset, rows = values["cohort.json"], values["baselines.json"]
    cases = probe.config_contract(config, asset)
    provenance = config["provenance"]
    asset_raw = (root / config["probe"]["cohort_path"]).read_bytes()
    if probe.digest(asset_raw) != provenance["cohort_sha256"] or json.loads(asset_raw) != asset:
        raise ValueError("Exact_dataset_SHA_required")
    validate_provenance_assets(config, root)
    source = {
        config["probe"]["cohort_path"]: asset_raw,
        provenance["model_manifest_path"]: (root / provenance["model_manifest_path"]).read_bytes(),
        "experiments/configs/" + config["run"]["name"] + ".toml": (
            run / "config.toml"
        ).read_bytes(),
    }
    for label in ("job_source", "builder_source"):
        raw = (root / provenance[label + "_path"]).read_bytes()
        if probe.digest(raw) != provenance[label + "_sha256"]:
            raise ValueError("Frozen_scientific_source_changed")
        source[provenance[label + "_path"]] = raw
    if (
        probe.digest(source[provenance["model_manifest_path"]])
        != provenance["model_manifest_sha256"]
    ):
        raise ValueError("Frozen_model_metadata_SHA_changed")
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if uploaded.testzip() is not None or len(set(uploaded.namelist())) != len(
            uploaded.namelist()
        ):
            raise ValueError("Uploaded_source_archive_invalid")
        if any(uploaded.read(path) != raw for path, raw in source.items()):
            raise ValueError("Actual_uploaded_source_config_asset_changed")
    startup.validate_startup_receipt(values["startup_validation.json"])
    if (
        not native.typed_equal(values["config_snapshot.json"], config)
        or not native.typed_equal(values["case_metadata.json"], cases)
        or values["responses.json"] != []
        or len(rows) != 2 * len(cases)
        or receipt.get("baseline_rows") != len(rows)
        or receipt.get("intervention_rows") != 0
    ):
        raise ValueError("Whole_once_per_input_mode_matrix_required")
    manifest = json.loads(source[provenance["model_manifest_path"]])["models"][
        config["model"]["id"]
    ]
    proof = values["model_proof.json"]
    if (
        values["model_manifest.json"] != manifest
        or proof.get("model_id") != manifest["id"]
        or proof.get("requested_revision") != manifest["revision"]
        or proof.get("config_sha256") != manifest["config_sha256"]
        or proof.get("verified_snapshot_shards") != manifest["shards"]
        or proof.get("head_dtype") != "torch.bfloat16"
        or proof.get("quantization_applied") is not False
        or proof.get("model_eval") is not True
        or proof.get("parameters_frozen") is not True
        or proof.get("SAE_loaded") is not False
    ):
        raise ValueError("Native_pinned_model_proof_required")
    runtime = {
        "model_id": config["model"]["id"],
        "model_revision": config["model"]["revision"],
        "dataset_sha256": config["provenance"]["cohort_sha256"],
        "source_generation_helper": "native strict_chat_inputs + one model.generate",
        "system_prompt": probe.SYSTEM,
        "runtime_suffix": probe.SUFFIX,
        "case_runtime_suffixes": {
            c["case_id"]: c.get("case_runtime_suffix", probe.SUFFIX) for c in cases
        },
        "generation": config["generation"],
        "model_proof": proof,
        "generation_retries": 0,
        "feature_selection_performed": False,
    }
    if not native.typed_equal(values["runtime.json"], runtime):
        raise ValueError("Actual_runtime_configuration_mismatch")
    states = torch.load(run / "artifacts/prefill_states.pt", map_location="cpu", weights_only=True)
    lookup = {case["case_id"]: case for case in cases}
    expected = {(cid, mode) for cid in lookup for mode in (False, True)}
    keys = [(row.get("case_id"), row.get("enable_thinking")) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Duplicate_or_missing_input_mode_rows")
    string_keys = {cid + ("::ON" if mode else "::OFF") for cid, mode in expected}
    if set(states) != string_keys or set(values["prompt_token_ids.json"]) != string_keys:
        raise ValueError("Whole_actual_prefill_and_prompt_inventory_required")
    for row in rows:
        key = row["case_id"] + ("::ON" if row["enable_thinking"] else "::OFF")
        audit_row(row, lookup[row["case_id"]], config, states[key], values["prompt_token_ids.json"])
        if states[key]["head_input"].shape != (manifest["hidden_size"],):
            raise ValueError("Model_specific_native_hidden_width_mismatch")
    summary = probe.behavior_summary(rows, cases, True)
    if not native.typed_equal(summary, values["summary.json"]):
        raise ValueError("Complete_summary_recount_mismatch")
    progress = values["progress.json"]
    if (
        progress.get("stage") != "complete"
        or progress.get("complete") is not True
        or progress.get("failed") is not False
        or progress.get("completed") != len(rows)
        or progress.get("total") != len(rows)
    ):
        raise ValueError("Actual_complete_progress_required")
    marker = f"DONE targeted multimodel behavior: {len(rows)} actual generations"
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Remote_DONE_required")
    return {
        "status": "verified_complete_multimodel_behavior",
        "run_name": config["run"]["name"],
        "model_id": config["model"]["id"],
        "model_revision": config["model"]["revision"],
        "dataset_sha256": provenance["cohort_sha256"],
        "summary": summary,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "feature_selection_allowed": False,
        "independent_final_test": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=STRUCTURAL_ASSET)
    parser.add_argument("--dataset-key", default="structural96")
    parser.add_argument(
        "--models", nargs="+", choices=tuple(probe.MODELS), default=["2B", "35B-A3B"]
    )
    parser.add_argument("--chunks", nargs="+", type=int)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if args.audit_run or args.analyze_run:
        result = audit_run(args.audit_run or args.analyze_run)
        if args.analyze_run:
            result["counts"] = {
                "cases": result["summary"]["n_cases"],
                "baselines": result["summary"]["n_baselines"],
                "interventions": 0,
            }
            result["signals"] = {
                "qualified_pairs": len(result["summary"]["qualified_pair_ids"]),
                "loose_OTHER_pairs": len(result["summary"]["loose_OTHER_pair_ids"]),
            }
            atomic_json(Path(args.analyze_run) / "analysis.json", result)
    else:
        files, jobs = build_inputs(
            args.dataset, dataset_key=args.dataset_key, model_keys=args.models, chunks=args.chunks
        )
        result = {
            "applied": False,
            "new_jobs": jobs,
            "proposed_files": {
                path: {"bytes": len(raw), "sha256": probe.digest(raw)}
                for path, raw in files.items()
            },
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

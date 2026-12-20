"""Pure structural screening proposal; explicit --apply is the only queue writer."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as screen  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts.append_greedy_counterfactual_behavior_20261006 import (  # noqa: E402
    integers,
    toml_value,
)
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import (  # noqa: E402
    sha256,
    typed_equal,
    verified_files,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402

QUEUE_PATH = "experiments/queues/greedy_20261006.json"
JOB_PATH = "experiments/jobs/greedy_structural_numeric_screen_v2.py"
BUILDER_PATH = "scripts/append_greedy_structural_numeric_screen_v2_20261006.py"
NATIVE_HELPER_PATH = "experiments/jobs/greedy_counterfactual_behavior.py"
LOADER_PATH = native.LOADER_PATH
CPU_PYTHON = "/home/jdj98/mindscopex_supervision/greedy_20261006/linux_cpu_audit/bin/python"
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "runtime.json",
    "model_proof.json",
    "baselines.json",
    "responses.json",
    "progress.json",
    "summary.json",
    "prompt_token_ids.json",
    "artifact_manifest.json",
)


def name_for(chunk):
    if type(chunk) is not int or chunk not in (1, 2, 3):
        raise ValueError("Chunk_1_2_3_required")
    return f"{screen.PREFIX}_c{chunk:02}"


def config_path(chunk):
    return f"experiments/configs/{name_for(chunk)}.toml"


def source_pins(root):
    paths = {
        "job_source": JOB_PATH,
        "builder_source": BUILDER_PATH,
        "native_behavior_helper_source": NATIVE_HELPER_PATH,
        "model_loader_source": LOADER_PATH,
        "original_scientific_job_source": screen.SCIENCE_JOB_PATH,
        "original_scientific_builder_source": screen.SCIENCE_BUILDER_PATH,
        "source_bootstrap": screen.BOOTSTRAP_PATH,
    }
    for path, expected in (
        (screen.SCIENCE_JOB_PATH, screen.SCIENCE_JOB_SHA),
        (screen.SCIENCE_BUILDER_PATH, screen.SCIENCE_BUILDER_SHA),
        (screen.BOOTSTRAP_PATH, screen.BOOTSTRAP_SHA),
    ):
        if sha256((root / path).read_bytes()) != expected:
            raise ValueError("Original_scientific_source_or_bootstrap_changed")
    return {key + "_sha256": sha256((root / path).read_bytes()) for key, path in paths.items()}


def config_recipe(chunk, root=ROOT):
    root = Path(root).resolve()
    return {
        "run": {"name": name_for(chunk), "job": screen.JOB},
        "model": {
            "id": native.MODEL,
            "revision": native.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": screen.MAIN_SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": screen.ASSET_PATH,
            "chunk": chunk,
            "templates": list(screen.TEMPLATES[(chunk - 1) * 4 : chunk * 4]),
            "layers": list(native.LAYERS),
            "split_recipe": screen.SPLIT_RECIPE,
        },
        "startup": screen.STARTUP_CONTRACT,
        "diagnostic": {
            "feature_selection_allowed": False,
            "automatic_sae_discovery_gate_allowed": False,
            "causal_interpretation_allowed": False,
            "independent_final_test": False,
        },
        "provenance": {
            "cohort_path": screen.ASSET_PATH,
            "cohort_sha256": sha256(screen.asset_bytes()),
            "model_config_sha256": native.CONFIG_SHA,
            **source_pins(root),
            "evaluation_role": screen.ROLE,
            "posthoc_development": True,
            "foil_observed_at_freeze": False,
            "preregistered_split_before_new_model_responses": True,
            "candidate_selection_split": "discovery",
            "all_64_chunk_conditions_evaluated": True,
            "goal_and_crt_scope_separately_reported": True,
            "interpretation_limit": screen.LIMITATION,
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def runtime_recipe(config, proof):
    return {
        "model_id": native.MODEL,
        "revision": native.REVISION,
        "model_config_sha256": native.CONFIG_SHA,
        "model_proof": proof,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "layers": list(native.LAYERS),
        "hidden_width": 4096,
        "block_path": native.BLOCK,
        "modes": [False, True],
        "seeds": [42],
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
        "chunk": config["probe"]["chunk"],
        "templates": config["probe"]["templates"],
        "source_pins": {
            k: v for k, v in config["provenance"].items() if k.endswith("source_sha256")
        },
        "startup_contract": screen.STARTUP_CONTRACT,
        "original_scientific_definitions_reused_exactly": True,
        "actual_prefill_inside_generate": True,
        "additional_standalone_forward": False,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
    }


def build_inputs(root=ROOT):
    root = Path(root).resolve()
    raw = screen.asset_bytes()
    files, additions = {screen.ASSET_PATH: raw}, []
    for chunk in (1, 2, 3):
        config = config_recipe(chunk, root)
        content = "# Frozen whole-family split; all theoretical foils are unvalidated.\n" + "".join(
            f"[{section}]\n"
            + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
            + "\n"
            for section, values in config.items()
        )
        if not typed_equal(tomllib.loads(content), config):
            raise ValueError("TOML_typed_roundtrip_mismatch")
        path = config_path(chunk)
        files[path] = content.encode()
        entry = job(
            name_for(chunk),
            path,
            "Screen every frozen question OFF/ON; only DISCOVERY pairs may become candidates.",
            timeout=7200,
        )
        entry.update(
            evaluation_role=screen.ROLE,
            max_attempts=1,
            min_remaining_seconds=900,
            expected_generations=64,
            expected_off_state_captures=32,
            feature_selection_allowed=False,
            causal_interpretation_allowed=False,
            scientific_replication_claim=False,
            independent_final_test=False,
            analysis=[
                {"argv": [CPU_PYTHON, BUILDER_PATH, option, "{run_dir}"], "timeout_seconds": 240}
                for option in ("--audit-run", "--analyze-run")
            ],
        )
        additions.append(entry)
    for path, data in files.items():
        existing = root / path
        if existing.exists() and existing.read_bytes() != data:
            raise ValueError("Existing_same_name_input_changed")
    return files, additions


def prepare(queue_path, *, root=ROOT, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    before = queue_path.read_bytes()
    plan = json.loads(before)
    files, additions = build_inputs(root)
    proposed = append_only(plan, additions)
    if apply:
        if build_inputs(root)[0] != files or queue_path.read_bytes() != before:
            raise ValueError("Source_or_queue_CAS_changed")
        for path, data in files.items():
            target = root / path
            if target.exists() and target.read_bytes() != data:
                raise ValueError("Frozen_input_CAS_changed")
        for path, data in files.items():
            target = root / path
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(data)
        for chunk in (1, 2, 3):
            validate_provenance_assets(config_recipe(chunk, root), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_CAS_changed")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "global_inputs": 96,
        "global_generations": 192,
        "interpretation_limit": screen.LIMITATION,
    }


def audit_row(row, case, states, prompt_map):
    if type(row) is not dict or any(not typed_equal(row.get(k), v) for k, v in case.items()):
        raise ValueError("Frozen_case_fact_gold_split_or_input_mismatch")
    thinking = row.get("enable_thinking")
    if type(thinking) is not bool or type(row.get("seed")) is not int or row["seed"] != 42:
        raise ValueError("Typed_mode_or_seed_mismatch")
    policy = native.policy(thinking)
    ids, generated, eos = (
        row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
    )
    if (
        not all(integers(value) for value in (ids, generated, eos))
        or len(eos) != len(set(eos))
        or any(t in eos for t in generated[:-1])
        or len(generated) > policy["max_new_tokens"]
        or not typed_equal(row.get("effective_generation_policy"), policy)
        or not typed_equal(prompt_map.get(case["case_id"] + ("::ON" if thinking else "::OFF")), ids)
        or row.get("model_id") != native.MODEL
        or row.get("use_cache") is not True
        or row.get("generation_reused_noop") is not False
        or type(row.get("max_retries")) is not int
        or row["max_retries"] != 0
        or type(row.get("generation_attempts")) is not int
        or row["generation_attempts"] != 1
        or row.get("retry_reasons") != []
        or row.get("attempt_history") != []
    ):
        raise ValueError("Actual_token_or_generation_policy_mismatch")
    multimodal = row.get("multimodal_text_content")
    if type(multimodal) is not bool:
        raise ValueError("Typed_native_content_required")
    messages = [
        {"role": role, "content": [{"type": "text", "text": text}] if multimodal else text}
        for role, text in (("system", screen.MAIN_SYSTEM), ("user", case["prompt"]))
    ]
    if (
        not typed_equal(row.get("chat_template_messages"), messages)
        or row.get("legacy_textual_thinking_fallback_used") is not False
    ):
        raise ValueError("Native_prompt_messages_mismatch")
    ended = generated[-1] in eos
    truncated = len(generated) >= policy["max_new_tokens"] and not ended
    decoded = row.get("decoded_generated_text")
    elapsed, reasoning = row.get("elapsed_seconds"), row.get("reasoning_tokens")
    if (
        type(decoded) is not str
        or type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed < 0
        or type(reasoning) is not int
        or not 0 <= reasoning <= len(generated)
        or (not thinking and reasoning != 0)
    ):
        raise ValueError("Actual_text_elapsed_or_reasoning_count_mismatch")
    synth = thinking and "<think>" not in decoded
    raw = "<think>\n" + decoded if synth else decoded
    reason, answer = split_qwen_thinking(raw)
    lure_case = native.LureCase(
        case_id=case["case_id"],
        family=case["primary_type"],
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=native.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reason,
        answer=answer,
        answer_label=classify_lure_answer(answer, lure_case),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=elapsed,
        seed=42,
        hit_max_tokens=truncated,
        reasoning_tokens=reasoning,
    )
    rescored = json.loads(json.dumps(numeric_behavior_row(response)))
    if any(not typed_equal(row.get(k), v) for k, v in rescored.items()):
        raise ValueError("Strict_final_raw_numeric_protocol_rescore_mismatch")
    observed = rescored["valid_complete_answer"] and rescored["answer_label"] == "lure"
    if (
        row.get("ended_with_eos") is not ended
        or row.get("thinking_open_tag_synthesized_from_prompt") is not synth
        or row.get("hypothesized_foil_observed_this_run") is not observed
        or row.get("behavior_label")
        != ("hypothesized_foil" if observed else rescored["answer_label"])
        or row.get("target_type") != case["primary_type"]
    ):
        raise ValueError("Behavior_foil_label_or_completion_mismatch")
    calls, hashes = {}, {}
    if not thinking:
        own = states[case["case_id"]]
        if (
            type(own) is not dict
            or set(own) != set(native.LAYERS)
            or any(type(k) is not int for k in own)
        ):
            raise ValueError("Four_actual_OFF_layers_required")
        for layer, vector in own.items():
            if (
                not torch.is_tensor(vector)
                or vector.dtype != torch.bfloat16
                or tuple(vector.shape) != (4096,)
                or not bool(torch.isfinite(vector).all())
            ):
                raise ValueError("BF16_actual_OFF_hidden_state_required")
            calls[str(layer)] = 1
            hashes[str(layer)] = native.tensor_sha256(vector)
    if (
        not typed_equal(row.get("captured_layers"), [] if thinking else list(native.LAYERS))
        or not typed_equal(row.get("prefill_calls"), calls)
        or not typed_equal(row.get("prefill_state_sha256"), hashes)
    ):
        raise ValueError("Exact_actual_OFF_capture_checksum_mismatch")


def audit_run(run_dir, *, root=ROOT):
    run, root = Path(run_dir), Path(root).resolve()
    submitted = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    chunk = submitted["probe"]["chunk"]
    files, _ = build_inputs(root)
    config = config_recipe(chunk, root)
    cases = screen.chunk_cases(screen.dataset(), chunk)
    values, hashes, receipt = verified_files(run, REQUIRED)
    manifest = values["artifact_manifest.json"]
    name = name_for(chunk)
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != screen.JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
        or (run / "config.toml").read_bytes() != files[config_path(chunk)]
        or not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["cohort.json"], screen.dataset())
        or not typed_equal(values["case_metadata.json"], cases)
    ):
        raise ValueError("Frozen_source_inventory_configuration_or_remote_identity_mismatch")
    with zipfile.ZipFile(run / "source.zip") as source:
        checks = {
            config_path(chunk): files[config_path(chunk)],
            screen.ASSET_PATH: files[screen.ASSET_PATH],
        }
        for path in (
            JOB_PATH,
            BUILDER_PATH,
            NATIVE_HELPER_PATH,
            LOADER_PATH,
            screen.SCIENCE_JOB_PATH,
            screen.SCIENCE_BUILDER_PATH,
            screen.BOOTSTRAP_PATH,
        ):
            checks[path] = (root / path).read_bytes()
        if (
            source.testzip() is not None
            or len(source.namelist()) != len(set(source.namelist()))
            or any(source.read(path) != data for path, data in checks.items())
        ):
            raise ValueError("Uploaded_actual_source_or_frozen_input_mismatch")
    screen.validate_startup_receipt(values["startup_validation.json"])
    proof = values["model_proof.json"]
    native.validate_model_proof(proof)
    if not typed_equal(values["runtime.json"], runtime_recipe(config, proof)):
        raise ValueError("Verified_actual_runtime_protocol_mismatch")
    rows = values["baselines.json"]
    if (
        type(rows) is not list
        or len(rows) != 64
        or values["responses.json"] != []
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 64
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 0
    ):
        raise ValueError("Full_64_actual_response_denominator_required")
    lookup, seen = {c["case_id"]: c for c in cases}, set()
    prompt_map = values["prompt_token_ids.json"]
    states = torch.load(
        run / "artifacts/off_prefill_states.pt", map_location="cpu", weights_only=True
    )
    if (
        type(prompt_map) is not dict
        or len(prompt_map) != 64
        or type(states) is not dict
        or set(states) != set(lookup)
    ):
        raise ValueError("Exact_32_OFF_state_and_64_prompt_inventory_required")
    for row in rows:
        if type(row) is not dict:
            raise ValueError("Behavior_row_object_required")
        identifier, thinking = row.get("case_id"), row.get("enable_thinking")
        if identifier not in lookup or type(thinking) is not bool or (identifier, thinking) in seen:
            raise ValueError("Foreign_duplicate_or_malformed_case_mode")
        seen.add((identifier, thinking))
        audit_row(row, lookup[identifier], states, prompt_map)
    if seen != {(identifier, thinking) for identifier in lookup for thinking in (False, True)}:
        raise ValueError("Complete_64_typed_matrix_required")
    progress = values["progress.json"]
    expected = {
        "stage": "complete",
        "completed": 64,
        "total": 64,
        "complete": True,
        "failed": False,
        "n_baselines": 64,
        "n_responses": 0,
        "off_captured_cases": 32,
    }
    if any(not typed_equal(progress.get(k), v) for k, v in expected.items()):
        raise ValueError("Typed_complete_progress_required")
    elapsed = progress.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Finite_elapsed_progress_required")
    summary = screen.summary(rows, cases, complete=True)
    if not typed_equal(values["summary.json"], summary):
        raise ValueError("Whole_denominator_behavior_summary_mismatch")
    if (
        "DONE structural numeric screen: 64 actual generations; 32 OFF four-layer captures"
        not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines()
    ):
        raise ValueError("Exact_remote_complete_DONE_required")
    return {
        "status": "verified_complete_development_structural_screen",
        "job": screen.JOB,
        "run_name": name,
        "chunk": chunk,
        "evaluation_role": screen.ROLE,
        "summary": summary,
        "model_proof": proof,
        "archive_sha256": receipt["archive_sha256"],
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "file_sha256": hashes,
        "off_states_sha256": sha256((run / "artifacts/off_prefill_states.pt").read_bytes()),
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "source_foils_validated_at_freeze": False,
    }


def analyze_run(run_dir, *, root=ROOT):
    proof = audit_run(run_dir, root=root)
    summary = proof["summary"]
    result = {
        **proof,
        "run_dir": str(Path(run_dir).resolve()),
        "layer": None,
        "groups": summary["groups"],
        "behavior_summary": summary,
        "counts": {
            "cases": 32,
            "semantic_groups": 4,
            "templates": 4,
            "baselines": 64,
            "generated_responses": 64,
            "interventions": 0,
            "truncated": summary["truncated"],
            "invalid_numeric": summary["invalid_numeric"],
        },
        "signals": {
            "behavior_discovery_qualified_pairs": summary["qualified_development_pairs"],
            "behavior_discovery_loose_OTHER_pairs": summary["loose_OTHER_development_pairs"],
            "reasoning_truncated_cases": sum(
                g["labels"].get("truncated", 0) for g in summary["groups"] if g["enable_thinking"]
            ),
            "feature_candidates": 0,
            "causal_rescues": 0,
        },
        "feature_selection_performed": False,
        "interpretation_limit": screen.LIMITATION,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default=str(ROOT / QUEUE_PATH))
    parser.add_argument("--apply", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analyze cannot mutate queue or generated inputs")
    result = (
        audit_run(args.audit_run)
        if args.audit_run
        else analyze_run(args.analyze_run)
        if args.analyze_run
        else prepare(args.queue, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

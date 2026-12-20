"""Pure, fixed 136-generation DEV screening proposal; only explicit --apply writes."""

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

if __name__ == "__main__":
    from scripts.cpu_audit_bridge import maybe_bridge_audit

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=str(ROOT))
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import atomic_json, validate_plan  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import (  # noqa: E402
    sha256,
    typed_equal,
    verified_files,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.build_greedy_type_screen_20261006 import (  # noqa: E402
    ASSET_PATH,
    LIMITATION,
    MAIN_SYSTEM,
    ROLE,
)
from scripts.build_greedy_type_screen_20261006 import (  # noqa: E402
    build_inputs as build_dataset,
)

NAME = "research_20261006_greedy_9b_counterfactual_type_screen"
JOB = "greedy_counterfactual_behavior"
CONFIG_PATH = f"experiments/configs/{NAME}.toml"
JOB_PATH = "experiments/jobs/greedy_counterfactual_behavior.py"
LOADER_PATH = "src/mindscopex_analysis/pinned_qwen35_9b.py"
QUEUE_PATH = "experiments/queues/greedy_20261006.json"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CONFIG_SHA = "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
ASSET_SHA = "fa52b2fb3ffb8b031992a02943c5f8f61b86e177582961458ab0a9395643ab61"
LAYERS = [15, 23, 27, 31]
SPLIT_RECIPE = {
    "unit": "template_primary_parameter_row_in_original_pair_order",
    "discovery_parameter_rows": [0, 1],
    "internal_heldout_development_parameter_rows": [2],
    "counterfactual_split": "safety_only",
    "known_development": True,
    "semantic_family_independent_split": False,
    "candidate_selection_split": "discovery",
    "heldout_feature_selection_allowed": False,
    "safety_feature_selection_allowed": False,
}
REQUIRED = (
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


def split_manifest(cohort):
    """Same source row order as the job; no labels/answers/outcomes enter splitting."""
    counts, output = {}, []
    for pair in cohort["pairs"]:
        template, index = pair["template_id"], -1
        if pair["pair_role"] == "candidate_primary":
            index = counts.get(template, 0)
            counts[template] = index + 1
            scope = "discovery" if index < 2 else "internal_heldout_development"
        elif pair["pair_role"] == "counterfactual":
            scope = "safety_only"
        else:
            raise ValueError("Unknown_frozen_pair_role")
        output.append(
            {
                "pair_id": pair["pair_id"],
                "template_id": template,
                "parameter_row_index": index,
                "split": scope,
            }
        )
    if len(counts) != 8 or set(counts.values()) != {3}:
        raise ValueError("Exactly_eight_three_row_templates_required")
    return output


def toml_value(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(k + " = " + toml_value(v) for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    if value is None:
        raise ValueError("Null_TOML_value_forbidden")
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def config_recipe(cohort):
    return {
        "run": {"name": NAME, "job": JOB},
        "model": {
            "id": MODEL,
            "revision": REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": MAIN_SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": ASSET_PATH,
            "layers": LAYERS,
            "split_recipe": SPLIT_RECIPE,
            "pair_split_manifest": split_manifest(cohort),
        },
        "diagnostic": {
            "feature_selection_allowed": False,
            "automatic_sae_discovery_gate_allowed": False,
            "causal_interpretation_allowed": False,
            "independent_final_test": False,
        },
        "provenance": {
            "cohort_path": ASSET_PATH,
            "cohort_sha256": ASSET_SHA,
            "model_config_sha256": CONFIG_SHA,
            "job_source_sha256": sha256((ROOT / JOB_PATH).read_bytes()),
            "model_loader_source_sha256": sha256((ROOT / LOADER_PATH).read_bytes()),
            "evaluation_role": ROLE,
            "posthoc_development": True,
            "foil_observed_at_freeze": False,
            "preregistered_split_before_new_model_responses": True,
            "all_136_conditions_evaluated": True,
            "independent_semantic_families": False,
            "candidate_selection_split": "discovery",
            "parent_failed_preflight_is_not_success_dependency": True,
            "interpretation_limit": LIMITATION,
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def build_inputs(root=ROOT):
    """Pure proposal; reads frozen development source, never new behavior outcomes."""
    root = Path(root).resolve()
    raw, _reference = build_dataset(root)
    if sha256(raw) != ASSET_SHA:
        raise ValueError("Frozen_68_question_asset_SHA_mismatch")
    config = config_recipe(json.loads(raw))
    content = "# Prespecified split; known DEVELOPMENT families, unvalidated foils.\n" + "".join(
        "["
        + section
        + "]\n"
        + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
        + "\n"
        for section, values in config.items()
    )
    if not typed_equal(tomllib.loads(content), config):
        raise ValueError("Fixed_TOML_roundtrip_mismatch")
    files = {CONFIG_PATH: content.encode(), ASSET_PATH: raw}
    for relative, proposal in files.items():
        path = root / relative
        if path.exists() and path.read_bytes() != proposal:
            raise ValueError("Existing_same_name_frozen_input_mismatch")
    entry = job(
        NAME,
        CONFIG_PATH,
        "Screen all 68 development questions OFF/ON; select only discovery behavior trends, "
        "keep internal heldout and counterfactual safety conditions separate.",
        timeout=7200,
    )
    entry.update(
        evaluation_role=ROLE,
        max_attempts=1,
        min_remaining_seconds=900,
        feature_selection_allowed=False,
        causal_interpretation_allowed=False,
        scientific_replication_claim=False,
        independent_final_test=False,
        expected_generations=136,
        expected_off_state_captures=68,
        analysis=[
            {
                "argv": ["{python}", "scripts/" + Path(__file__).name, option, "{run_dir}"],
                "timeout_seconds": 180,
            }
            for option in ("--audit-run", "--analyze-run")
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
        if build_inputs(root)[0] != files or queue_path.read_bytes() != before:
            raise ValueError("Source_or_queue_changed_during_proposal")
        for relative, raw in files.items():
            path = root / relative
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("Frozen_input_changed_during_proposal")
        for relative, raw in files.items():
            path = root / relative
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(raw)
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_changed_during_proposal")
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "interpretation_limit": LIMITATION,
    }


def integers(value, *, nonempty=True):
    return (
        isinstance(value, list)
        and (bool(value) or not nonempty)
        and all(type(v) is int and 0 <= v < 248320 for v in value)
    )


def audit_run(run_dir, *, root=ROOT):
    """Full exact matrix/receipt audit; cannot certify SAE or an independent benchmark."""
    import torch

    from experiments.jobs import greedy_counterfactual_behavior as behavior
    from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row
    from mindscopex_analysis.generation import QwenTextResponse, classify_lure_answer
    from mindscopex_analysis.qwen_scope import split_qwen_thinking

    run, root = Path(run_dir), Path(root).resolve()
    files, _ = build_inputs(root)
    config = tomllib.loads(files[CONFIG_PATH].decode())
    cohort = json.loads(files[ASSET_PATH])
    cases = behavior.inventory(cohort)
    values, hashes, receipt = verified_files(run, REQUIRED)
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != NAME
        or manifest.get("job") != JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + NAME
    ):
        raise ValueError("Remote_artifact_identity_mismatch")
    if (
        (run / "config.toml").read_bytes() != files[CONFIG_PATH]
        or not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["cohort.json"], cohort)
        or not typed_equal(values["case_metadata.json"], cases)
    ):
        raise ValueError("Frozen_config_inventory_or_preregistered_split_mismatch")
    with zipfile.ZipFile(run / "source.zip") as source:
        if (
            source.testzip() is not None
            or len(source.namelist()) != len(set(source.namelist()))
            or source.read(CONFIG_PATH) != files[CONFIG_PATH]
            or source.read(ASSET_PATH) != files[ASSET_PATH]
            or sha256(source.read(JOB_PATH)) != config["provenance"]["job_source_sha256"]
            or sha256(source.read(LOADER_PATH))
            != config["provenance"]["model_loader_source_sha256"]
        ):
            raise ValueError("Uploaded_frozen_source_input_mismatch")
    proof = values["model_proof.json"]
    behavior.validate_model_proof(proof)
    runtime = values["runtime.json"]
    expected_runtime = {
        "model_id": MODEL,
        "revision": REVISION,
        "model_config_sha256": CONFIG_SHA,
        "model_proof": proof,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "layers": LAYERS,
        "hidden_width": 4096,
        "block_path": behavior.BLOCK,
        "modes": [False, True],
        "seeds": [42],
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
        "feature_selection_allowed": False,
        "job_source_sha256": config["provenance"]["job_source_sha256"],
        "model_loader_source_sha256": config["provenance"]["model_loader_source_sha256"],
        "actual_prefill_inside_generate": True,
        "additional_standalone_forward": False,
    }
    if not typed_equal(runtime, expected_runtime):
        raise ValueError("Actual_runtime_verified_model_or_protocol_mismatch")
    rows = values["baselines.json"]
    if (
        not isinstance(rows, list)
        or len(rows) != 136
        or values["responses.json"] != []
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != 136
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 0
    ):
        raise ValueError("All_136_actual_response_denominator_required")
    lookup = {case["case_id"]: case for case in cases}
    prompt_map, seen = values["prompt_token_ids.json"], set()
    if not isinstance(prompt_map, dict) or len(prompt_map) != 136:
        raise ValueError("Actual_prompt_token_inventory_mismatch")
    states = torch.load(
        run / "artifacts/off_prefill_states.pt", map_location="cpu", weights_only=True
    )
    if not isinstance(states, dict) or set(states) != set(lookup):
        raise ValueError("All_68_OFF_state_capture_denominator_required")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Malformed_behavior_row")
        identifier, thinking = row.get("case_id"), row.get("enable_thinking")
        if (
            identifier not in lookup
            or type(thinking) is not bool
            or type(row.get("seed")) is not int
            or row["seed"] != 42
        ):
            raise ValueError("Foreign_case_mode_or_seed")
        key = (identifier, thinking)
        if key in seen:
            raise ValueError("Duplicate_case_mode_response")
        seen.add(key)
        case = lookup[identifier]
        if any(not typed_equal(row.get(k), v) for k, v in case.items()):
            raise ValueError("Original_question_gold_metadata_or_split_mismatch")
        effective = behavior.policy(thinking)
        multimodal = row.get("multimodal_text_content")
        if type(multimodal) is not bool:
            raise ValueError("Actual_native_chat_template_content_mode_required")
        messages = [
            {"role": role, "content": [{"type": "text", "text": text}] if multimodal else text}
            for role, text in (("system", MAIN_SYSTEM), ("user", case["prompt"]))
        ]
        if (
            not typed_equal(row.get("chat_template_messages"), messages)
            or row.get("legacy_textual_thinking_fallback_used") is not False
        ):
            raise ValueError("Actual_native_chat_prompt_metadata_or_legacy_fallback_mismatch")
        ids, generated, eos = (
            row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
        )
        if (
            not all(integers(v) for v in (ids, generated, eos))
            or len(eos) != len(set(eos))
            or any(token in eos for token in generated[:-1])
            or len(generated) > effective["max_new_tokens"]
            or not typed_equal(prompt_map.get(identifier + ("::ON" if thinking else "::OFF")), ids)
            or not typed_equal(row.get("effective_generation_policy"), effective)
            or row.get("model_id") != MODEL
            or row.get("use_cache") is not True
            or row.get("generation_reused_noop") is not False
            or type(row.get("max_retries")) is not int
            or row["max_retries"] != 0
            or type(row.get("generation_attempts")) is not int
            or row["generation_attempts"] != 1
            or row.get("retry_reasons") != []
            or row.get("attempt_history") != []
        ):
            raise ValueError("Actual_generation_tokens_or_greedy_policy_mismatch")
        ended = generated[-1] in eos
        truncated = len(generated) >= effective["max_new_tokens"] and not ended
        decoded = row.get("decoded_generated_text")
        if not isinstance(decoded, str):
            raise ValueError("Actual_decoded_generated_text_required")
        synth = thinking and "<think>" not in decoded
        raw = "<think>\n" + decoded if synth else decoded
        reason, answer = split_qwen_thinking(raw)
        elapsed, reasoning = row.get("elapsed_seconds"), row.get("reasoning_tokens")
        if (
            type(elapsed) not in (int, float)
            or not math.isfinite(elapsed)
            or elapsed < 0
            or type(reasoning) is not int
            or reasoning < 0
            or reasoning > len(generated)
            or (not thinking and reasoning != 0)
        ):
            raise ValueError("Actual_elapsed_or_reasoning_token_count_mismatch")
        response = QwenTextResponse(
            model_id=MODEL,
            case_id=identifier,
            family=case["primary_type"],
            enable_thinking=thinking,
            prompt=case["prompt"],
            correct_answer=case["correct_answer"],
            lure_answer=case["lure_answer"],
            raw_text=raw,
            thinking=reason,
            answer=answer,
            answer_label=classify_lure_answer(
                answer,
                behavior.LureCase(
                    case_id=identifier,
                    family=case["primary_type"],
                    prompt=case["prompt"],
                    correct_answer=case["correct_answer"],
                    lure_answer=case["lure_answer"],
                ),
            ),
            input_tokens=len(ids),
            output_tokens=len(generated),
            elapsed_seconds=elapsed,
            seed=42,
            hit_max_tokens=truncated,
            reasoning_tokens=reasoning,
        )
        rescored = json.loads(json.dumps(numeric_behavior_row(response)))
        if any(not typed_equal(row.get(k), v) for k, v in rescored.items()):
            raise ValueError("Strict_raw_final_answer_or_protocol_rescore_mismatch")
        observed = rescored["valid_complete_answer"] and rescored["answer_label"] == "lure"
        if (
            row.get("ended_with_eos") is not ended
            or row.get("thinking_open_tag_synthesized_from_prompt") is not synth
            or row.get("hypothesized_foil_observed_this_run") is not observed
            or row.get("behavior_label")
            != ("hypothesized_foil" if observed else rescored["answer_label"])
            or row.get("target_type") != case["primary_type"]
        ):
            raise ValueError("Hypothesized_foil_or_completion_label_mismatch")
        expected_layers = [] if thinking else LAYERS
        expected_calls = {} if thinking else {str(layer): 1 for layer in LAYERS}
        expected_hashes = {}
        if not thinking:
            own = states[identifier]
            if (
                not isinstance(own, dict)
                or set(own) != set(LAYERS)
                or any(type(layer) is not int for layer in own)
            ):
                raise ValueError("Actual_OFF_layer_topology_mismatch")
            for layer, vector in own.items():
                if (
                    not torch.is_tensor(vector)
                    or vector.dtype != torch.bfloat16
                    or tuple(vector.shape) != (4096,)
                    or not bool(torch.isfinite(vector).all())
                ):
                    raise ValueError("Actual_OFF_BF16_hidden_state_mismatch")
                expected_hashes[str(layer)] = behavior.tensor_sha256(vector)
        if (
            not typed_equal(row.get("captured_layers"), expected_layers)
            or not typed_equal(row.get("prefill_calls"), expected_calls)
            or not typed_equal(row.get("prefill_state_sha256"), expected_hashes)
        ):
            raise ValueError("Actual_OFF_prefill_calls_or_tensor_checksum_mismatch")
    if seen != {(identifier, thinking) for identifier in lookup for thinking in (False, True)}:
        raise ValueError("All_136_exact_case_mode_matrix_required")
    progress = values["progress.json"]
    expected_progress = {
        "stage": "complete",
        "completed": 136,
        "total": 136,
        "complete": True,
        "failed": False,
        "n_baselines": 136,
        "n_responses": 0,
        "off_captured_cases": 68,
    }
    if any(not typed_equal(progress.get(k), v) for k, v in expected_progress.items()):
        raise ValueError("Full_typed_progress_denominator_mismatch")
    elapsed = progress.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Full_progress_elapsed_time_mismatch")
    summary = behavior.behavior_summary(rows, cases, complete=True)
    if not typed_equal(values["summary.json"], summary):
        raise ValueError("Descriptive_all_condition_summary_mismatch")
    return {
        "status": "verified_complete_development_behavior_screen",
        "run_name": NAME,
        "job": JOB,
        "evaluation_role": ROLE,
        "summary": summary,
        "model_proof": proof,
        "archive_sha256": receipt["archive_sha256"],
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "file_sha256": hashes,
        "off_states_sha256": sha256((run / "artifacts/off_prefill_states.pt").read_bytes()),
        "source_foils_validated_at_freeze": False,
        "feature_selection_allowed": False,
        "automatic_sae_discovery_gate_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "interpretation_limit": LIMITATION,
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
            "cases": 68,
            "semantic_groups": 7,
            "templates": 8,
            "baselines": 136,
            "interventions": 0,
            "generated_responses": 136,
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
        parser.error("Audit/analyze cannot apply or mutate the queue")
    if args.audit_run:
        result = audit_run(args.audit_run)
    elif args.analyze_run:
        result = analyze_run(args.analyze_run)
    else:
        result = prepare(args.queue, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

"""Pure four-job 27B comparison proposal with a separate exact source bridge."""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import greedy_counterfactual_behavior as native  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_27b as probe  # noqa: E402
from experiments.jobs import greedy_structural_numeric_screen_v2 as science  # noqa: E402
from experiments.jobs.cohort_reasoning_behavior import numeric_behavior_row  # noqa: E402
from experiments.jobs.sae_precision_bridge import CASE_IDS, tensor_digest  # noqa: E402
from experiments.runners.config import validate_provenance_assets  # noqa: E402
from experiments.runners.overnight_research import (  # noqa: E402
    atomic_json,
    fingerprint,
    validate_plan,
)
from mindscopex_analysis.generation import (  # noqa: E402
    QwenTextResponse,
    classify_lure_answer,
    split_qwen_thinking,
)
from scripts import append_greedy_strength_precision_curve_20261006 as curve  # noqa: E402
from scripts import append_greedy_structural_numeric_screen_v2_20261006 as original  # noqa: E402
from scripts.append_greedy_counterfactual_behavior_20261006 import (  # noqa: E402
    integers,
    toml_value,
)
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_hagendorff_transfer_20261006 import run_directory  # noqa: E402
from scripts.append_greedy_output_sensitivity_20261006 import frozen_source  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import (  # noqa: E402
    sha256,
    typed_equal,
    verified_files,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

screen = probe
QUEUE_PATH = original.QUEUE_PATH
STATE_PATH = "results/analysis/greedy_20261006/state.json"
JOB_PATH = "experiments/jobs/greedy_structural_numeric_screen_27b.py"
BUILDER_PATH = "scripts/append_greedy_structural_numeric_screen_27b_20261006.py"
BRIDGE_ASSET_PATH = "experiments/assets/greedy_20261006_structural_27b_source_bridge.json"
ANCHOR_PATH = "experiments/assets/greedy_20261006_structural_27b_source_anchors.pt"
CPU_PYTHON = original.CPU_PYTHON
SOURCE_MAIN = "research_20261006_greedy_l55_matched_main_anchor"
SOURCE_CURVE = "research_20261006_greedy_l55_strength_precision_curve"
MAIN_RUN = "results/runs/20261006-093428_" + SOURCE_MAIN
CURVE_RUN = "results/runs/20261006-151459_" + SOURCE_CURVE
MAIN_ARCHIVE = "d83c773d7c9984a6831a22ce827d742b9df01a5251105a900bb85bfd2d533550"
CURVE_ARCHIVE = "d561c39f22ab1dea8c749ad6ba0027fced0a1ef5a4d4ca32bcb53db684f86e06"
SOURCE_PATHS = {
    "job_source": JOB_PATH,
    "builder_source": BUILDER_PATH,
    "generation_source": "src/mindscopex_analysis/generation.py",
    "model_loader_source": "src/mindscopex_analysis/models.py",
    "native_behavior_helper_source": original.NATIVE_HELPER_PATH,
    "precision_helper_source": "experiments/jobs/sae_precision_bridge.py",
    "prefill_helper_source": "src/mindscopex_analysis/generation_patching.py",
    "original_scientific_job_source": science.SCIENCE_JOB_PATH,
    "startup_revision_job_source": "experiments/jobs/greedy_structural_numeric_screen_v2.py",
    "original_scientific_builder_source": science.SCIENCE_BUILDER_PATH,
    "startup_revision_builder_source": original.BUILDER_PATH,
    "source_bootstrap": science.BOOTSTRAP_PATH,
}
REQUIRED = (
    "startup_validation.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "source_checkpoint.json",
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
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def name_for(chunk):
    if type(chunk) is not int or chunk not in (0, 1, 2, 3):
        raise ValueError("Bridge0_or_chunk1_2_3_required")
    return probe.BRIDGE_NAME if chunk == 0 else probe.PREFIX + f"_c{chunk:02}"


def config_path(chunk):
    return "experiments/configs/" + name_for(chunk) + ".toml"


def completed_source(root, plan, state, name, relative):
    entry = next((j for j in plan["jobs"] if j["id"] == name), None)
    prior = state.get("jobs", {}).get(name, {})
    run = (root / relative).resolve()
    if (
        entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
        or prior.get("config") != entry["config"]
        or run_directory(root, prior.get("run_dir")) != run
        or (run / "config.toml").read_bytes() != (root / entry["config"]).read_bytes()
    ):
        raise ValueError("Exact_completed_frozen_27B_source_required")
    return run, {
        "job_id": name,
        "job_fingerprint": prior["fingerprint"],
        "run_directory": relative,
        "config_sha256": sha256((run / "config.toml").read_bytes()),
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "collection_receipt_sha256": sha256((run / "collection_receipt.json").read_bytes()),
    }


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    main, main_proof = completed_source(root, plan, state, SOURCE_MAIN, MAIN_RUN)
    current, curve_proof = completed_source(root, plan, state, SOURCE_CURVE, CURVE_RUN)
    pinned = frozen_source(root)
    if pinned["run"] != main or pinned["archive_sha256"] != MAIN_ARCHIVE:
        raise ValueError("Original_matched_MAIN_source_changed")
    audited = curve.audit_run(current, root=root, plan=plan, state=state)
    if audited.get("strength_precision_gate") is not True:
        raise ValueError("Original_strength_source_all_gates_required")
    values, hashes, receipt = curve.verify_full_bundle(current)
    main_values, main_hashes, main_receipt = curve.verify_full_bundle(
        main,
        (
            "baselines.json",
            "summary.json",
            "artifact_manifest.json",
            "prompt_token_ids.json",
            "progress.json",
            "runtime.json",
        ),
    )
    if receipt["archive_sha256"] != CURVE_ARCHIVE or main_receipt["archive_sha256"] != MAIN_ARCHIVE:
        raise ValueError("Exact_original_FULL_source_archive_required")
    with zipfile.ZipFile(current / "source.zip") as uploaded:
        if uploaded.testzip() is not None or uploaded.namelist().count(curve.ANCHOR_PATH) != 1:
            raise ValueError("Original_source_anchor_archive_invalid")
        anchor_raw = uploaded.read(curve.ANCHOR_PATH)
    if anchor_raw != (root / curve.ANCHOR_PATH).read_bytes():
        raise ValueError("Source_anchor_bytes_changed")
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    original_cases = values["original_cohort.json"]["cases"]
    source_rows = {
        r["case_id"]: r
        for r in values["response_ledger.json"]
        if r["phase"] == "bf16_initial" and r["arm"] == "baseline"
    }
    main_rows = {r["case_id"]: r for r in main_values["baselines.json"]}
    main_states = torch.load(main / "artifacts/states.pt", map_location="cpu", weights_only=True)
    cases = []
    for cid, old in zip(CASE_IDS, original_cases, strict=True):
        row, source_row, h0 = source_rows[cid], main_rows[cid], anchors["states"][cid]
        if (
            old["case_id"] != cid
            or not probe.state_ok(h0)
            or not torch.equal(h0, main_states[cid])
            or row["raw_text"] != source_row["raw_text"]
            or old["prompt"] != source_row["prompt"]
            or old["source_prompt_token_ids"] != main_values["prompt_token_ids.json"][cid]
            or row["source_h0_bit_exact"] is not True
        ):
            raise ValueError("Four_original_prefixes_h0_and_raw_must_match_MAIN")
        cases.append(
            {
                "case_id": cid,
                "condition": old["condition"],
                "prompt": old["prompt"],
                "correct_answer": old["correct_answer"],
                "lure_answer": old["lure_answer"],
                "primary_type": "numeric_control"
                if old["condition"] == "numeric_control"
                else "premise",
                "source_raw_text": row["raw_text"],
                "source_prompt_token_ids": old["source_prompt_token_ids"],
                "source_h0_sha256": tensor_digest(h0),
                "source_first_token_logits": row["first_token_logits"],
                "semantic_group": "arithmetic_control"
                if old["condition"] == "numeric_control"
                else "legacy_cat_state",
                "evaluation_role": probe.BRIDGE_ROLE,
                "known_development": True,
            }
        )
    snapshots = values["phase_weight_snapshots.json"]
    expected = {k: v for k, v in snapshots[0].items() if k != "phase"}
    if snapshots[0]["phase"] != "bf16_initial" or expected["head_dtype"] != "torch.bfloat16":
        raise ValueError("Original_named_parameter_BF16_snapshot_required")
    for proof, own_hashes, own_receipt in (
        (main_proof, main_hashes, main_receipt),
        (curve_proof, hashes, receipt),
    ):
        proof.update(archive_sha256=own_receipt["archive_sha256"], file_sha256=own_hashes)
    return {
        "evaluation_role": probe.BRIDGE_ROLE,
        "cases": cases,
        "expected_weight_snapshot": expected,
        "source_provenance": {"MAIN": main_proof, "strength": curve_proof},
        "source_system_prompt": probe.MAIN_SYSTEM,
        "anchor_sha256": sha256(anchor_raw),
        "feature_selection_allowed": False,
        "independent_final_test": False,
        "named_parameter_identity_used": True,
        "HF_metadata_alone_used_as_weight_proof": False,
        "original_four_source_cases_only": True,
        "ON_source_regeneration": False,
    }, anchor_raw


def source_pins(root):
    for path, expected in (
        (science.SCIENCE_JOB_PATH, science.SCIENCE_JOB_SHA),
        (science.SCIENCE_BUILDER_PATH, science.SCIENCE_BUILDER_SHA),
        (science.BOOTSTRAP_PATH, science.BOOTSTRAP_SHA),
    ):
        if sha256((root / path).read_bytes()) != expected:
            raise ValueError("Original_scientific_source_or_bootstrap_changed")
    return {
        key + "_sha256": sha256((root / path).read_bytes()) for key, path in SOURCE_PATHS.items()
    }


def config_recipe(chunk, source, anchor_raw, root=ROOT):
    return {
        "run": {"name": name_for(chunk), "job": probe.JOB},
        "model": {"id": probe.MODEL, "dtype": "bfloat16", "device_map": "auto"},
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False] if chunk == 0 else [False, True],
            "system_prompt": probe.MAIN_SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": probe.ASSET_PATH,
            "chunk": chunk,
            "stage": "source_bridge" if chunk == 0 else "structural_behavior",
            "layers": list(probe.LAYERS),
            "split_recipe": probe.SPLIT_RECIPE,
        },
        "continuity": {
            "source_bridge_path": BRIDGE_ASSET_PATH,
            "source_bridge_sha256": sha256(encoded(source)),
            "source_anchor_path": ANCHOR_PATH,
            "source_anchor_sha256": sha256(anchor_raw),
            "expected_weight_snapshot_sha256": sha256(encoded(source["expected_weight_snapshot"])),
            "required_bridge_job": probe.BRIDGE_NAME,
            "parameter_check_before_generation": True,
            "all_named_parameter_SHA_exact": True,
            "HF_metadata_alone_used_as_weight_proof": False,
        },
        "startup": probe.STARTUP_CONTRACT,
        "provenance": {
            "cohort_path": probe.ASSET_PATH,
            "cohort_sha256": sha256(probe.asset_bytes()),
            "evaluation_role": probe.BRIDGE_ROLE if chunk == 0 else probe.ROLE,
            "feature_selection_allowed": False,
            "causal_interpretation_allowed": False,
            "independent_final_test": False,
            "posthoc_development": True,
            **source_pins(root),
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }


def validate_inputs(config, source, anchor_raw, *, root=ROOT):
    chunk = config.get("probe", {}).get("chunk")
    if not typed_equal(config, config_recipe(chunk, source, anchor_raw, root)):
        raise ValueError("Frozen_27B_source_and_generation_recipe_mismatch")
    if (
        source.get("source_system_prompt") != probe.MAIN_SYSTEM
        or sha256(anchor_raw) != source.get("anchor_sha256")
        or [c["case_id"] for c in source["cases"]] != list(CASE_IDS)
    ):
        raise ValueError("Exact_four_source_cases_and_anchor_required")
    anchors = torch.load(io.BytesIO(anchor_raw), map_location="cpu", weights_only=True)
    if set(anchors["states"]) != set(CASE_IDS):
        raise ValueError("Exact_source_anchor_inventory_required")
    for case in source["cases"]:
        value = anchors["states"][case["case_id"]]
        if not probe.state_ok(value) or tensor_digest(value) != case["source_h0_sha256"]:
            raise ValueError("Frozen_BF16_source_h0_digest_mismatch")


def runtime_recipe(config, proof):
    return {
        "model_id": probe.MODEL,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "layers": list(probe.LAYERS),
        "hidden_width": probe.WIDTH,
        "block_path": probe.BLOCK,
        "model_proof": proof,
        "modes": config["generation"]["thinking_modes"],
        "seeds": [42],
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
        "stage": config["probe"]["stage"],
        "chunk": config["probe"]["chunk"],
        "actual_prefill_inside_generate": True,
        "additional_standalone_forward": False,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "source_named_parameters_verified_before_generation": True,
    }


def bridge_summary(rows, *, complete, source_gate):
    return {
        "job": probe.JOB,
        "evaluation_role": probe.BRIDGE_ROLE,
        "status": "completed_source_model_continuity_bridge" if complete else "partial",
        "n_cases": 4,
        "n_baselines": len(rows),
        "n_responses": 0,
        "n_identity": sum(r["arm"] == "identity" for r in rows),
        "planned_generations": 8,
        "total_generated_responses": len(rows),
        "all_conditions_complete": complete,
        "source_model_continuity_gate": source_gate,
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
    }


def build_inputs(root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    source, anchor_raw = source_inputs(root, plan, state)
    files = {
        probe.ASSET_PATH: probe.asset_bytes(),
        BRIDGE_ASSET_PATH: encoded(source),
        ANCHOR_PATH: anchor_raw,
    }
    additions = []
    for chunk in (0, 1, 2, 3):
        config = config_recipe(chunk, source, anchor_raw, root)
        raw_config = "# Frozen 27B source continuation; same structural96 input asset.\n" + "".join(
            f"[{section}]\n"
            + "".join(k + " = " + toml_value(v) + "\n" for k, v in values.items())
            + "\n"
            for section, values in config.items()
        )
        if not typed_equal(tomllib.loads(raw_config), config):
            raise ValueError("Typed_TOML_roundtrip_required")
        files[config_path(chunk)] = raw_config.encode()
        dependencies = [SOURCE_MAIN, SOURCE_CURVE] if chunk == 0 else [probe.BRIDGE_NAME]
        condition = (
            None
            if chunk == 0
            else {
                "job": probe.BRIDGE_NAME,
                "relative_path": "analysis.json",
                "json_key": "signals.source_model_continuity_gate",
                "op": "==",
                "value": 1,
            }
        )
        entry = job(
            name_for(chunk),
            config_path(chunk),
            probe.LIMITATION,
            timeout=1800 if chunk == 0 else 7200,
            dependencies=dependencies,
            when=condition,
        )
        entry.update(
            evaluation_role=probe.BRIDGE_ROLE if chunk == 0 else probe.ROLE,
            max_attempts=1,
            min_remaining_seconds=600 if chunk == 0 else 900,
            expected_generations=8 if chunk == 0 else 64,
            expected_off_state_captures=4 if chunk == 0 else 32,
            source_parameter_continuity_required=True,
            feature_selection_allowed=False,
            causal_interpretation_allowed=False,
            independent_final_test=False,
            analysis=[
                {"argv": [CPU_PYTHON, BUILDER_PATH, option, "{run_dir}"], "timeout_seconds": 300}
                for option in ("--audit-run", "--analyze-run")
            ],
        )
        additions.append(entry)
    for path, raw in files.items():
        if (root / path).exists() and (root / path).read_bytes() != raw:
            raise ValueError("Existing_same_name_27B_input_changed")
    return files, additions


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
        or row.get("model_id") != probe.MODEL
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
        model_id=probe.MODEL,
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
            or set(own) != set(probe.LAYERS)
            or any(type(k) is not int for k in own)
        ):
            raise ValueError("Three_actual_OFF_layers_required")
        for layer, vector in own.items():
            if (
                not torch.is_tensor(vector)
                or vector.dtype != torch.bfloat16
                or tuple(vector.shape) != (probe.WIDTH,)
                or not bool(torch.isfinite(vector).all())
            ):
                raise ValueError("BF16_actual_OFF_hidden_state_required")
            calls[str(layer)] = 1
            hashes[str(layer)] = native.tensor_sha256(vector)
    if (
        not typed_equal(row.get("captured_layers"), [] if thinking else list(probe.LAYERS))
        or not typed_equal(row.get("prefill_calls"), calls)
        or not typed_equal(row.get("prefill_state_sha256"), hashes)
    ):
        raise ValueError("Exact_actual_OFF_capture_checksum_mismatch")
    applied = None if thinking else tensor_digest(states[case["case_id"]][55])
    if (
        not typed_equal(row.get("applied_l55_sha256"), applied)
        or type(row.get("legacy_helper_truncated_flag")) is not bool
        or row.get("truncation_policy") != "actual_model_generation_config_EOS_no_token_changes"
    ):
        raise ValueError("Actual_applied_h0_or_EOS_bookkeeping_missing")


def validate_parameter_proof(proof, source):
    expected = source["expected_weight_snapshot"]
    flags = {
        "model_id": probe.MODEL,
        "source_checkpoint_parameter_continuity_established": True,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "all_parameters_frozen": True,
        "HF_metadata_alone_used_as_weight_proof": False,
        "SAE_loaded": False,
        "named_parameters_unchanged_after_generation": True,
        "named_parameter_snapshot": expected,
        "final_named_parameter_snapshot": expected,
    }
    if type(proof) is not dict or any(not typed_equal(proof.get(k), v) for k, v in flags.items()):
        raise ValueError("Exact_named_parameter_source_continuity_before_after_required")
    commit = proof.get("raw_config_commit_hash")
    if "raw_config_commit_hash" not in proof or (
        commit is not None
        and (type(commit) is not str or not re.fullmatch(r"[0-9a-f]{40}", commit))
    ):
        raise ValueError("Nullable_raw_commit_metadata_not_a_weight_proof")


def bridge_evidence(root, plan, state):
    entry = next((j for j in plan["jobs"] if j["id"] == probe.BRIDGE_NAME), None)
    prior = state.get("jobs", {}).get(probe.BRIDGE_NAME, {})
    if (
        entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(entry)
    ):
        raise ValueError("Completed_27B_source_bridge_FULL_required")
    run = run_directory(root, prior.get("run_dir"))
    proof = audit_run(run, root=root, plan=plan, state=state)
    if (
        proof.get("source_model_continuity_gate") is not True
        or prior.get("config") != entry["config"]
    ):
        raise ValueError("Original_source_bridge_gate_not_passed")
    return {
        "job_id": probe.BRIDGE_NAME,
        "fingerprint": prior["fingerprint"],
        "run_directory": run.relative_to(root).as_posix(),
        "archive_sha256": proof["archive_sha256"],
        "config_sha256": sha256((run / "config.toml").read_bytes()),
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "file_sha256": proof["file_sha256"],
        "source_model_continuity_gate": True,
    }


def audit_run(run_dir, *, root=ROOT, plan=None, state=None):
    root, run = Path(root).resolve(), Path(run_dir).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Existing_repository_run_required")
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = state if state is not None else json.loads((root / STATE_PATH).read_bytes())
    files, _ = build_inputs(root, plan, state)
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    chunk = config.get("probe", {}).get("chunk")
    if (run / "config.toml").read_bytes() != files[config_path(chunk)]:
        raise ValueError("Frozen_submitted_27B_config_changed")
    source = json.loads(files[BRIDGE_ASSET_PATH])
    validate_inputs(config, source, files[ANCHOR_PATH], root=root)
    validate_provenance_assets(config, root)
    values, hashes, receipt = verified_files(run, REQUIRED)
    name, bridge = name_for(chunk), chunk == 0
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != name
        or manifest.get("job") != probe.JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + name
    ):
        raise ValueError("Exact_remote_27B_run_identity_required")
    cases = source["cases"] if bridge else probe.chunk_cases(probe.dataset(), chunk)
    if (
        not typed_equal(values["config_snapshot.json"], config)
        or not typed_equal(values["cohort.json"], probe.dataset())
        or not typed_equal(values["case_metadata.json"], cases)
        or not typed_equal(values["source_checkpoint.json"], source)
        or (run / "artifacts/source_anchors.pt").read_bytes() != files[ANCHOR_PATH]
    ):
        raise ValueError("Actual_frozen_96_questions_and_source_checkpoint_changed")
    with zipfile.ZipFile(run / "source.zip") as uploaded:
        if uploaded.testzip() is not None or len(uploaded.namelist()) != len(
            set(uploaded.namelist())
        ):
            raise ValueError("Uploaded_source_CRC_or_duplicate_invalid")
        checks = {
            path: raw
            for path, raw in files.items()
            if path
            in (
                probe.ASSET_PATH,
                BRIDGE_ASSET_PATH,
                ANCHOR_PATH,
                config_path(chunk),
            )
        }
        checks.update({path: (root / path).read_bytes() for path in SOURCE_PATHS.values()})
        if any(uploaded.read(path) != raw for path, raw in checks.items()):
            raise ValueError("Actual_uploaded_source_or_frozen_assets_changed")
    science.validate_startup_receipt(values["startup_validation.json"])
    proof = values["model_proof.json"]
    validate_parameter_proof(proof, source)
    if not typed_equal(values["runtime.json"], runtime_recipe(config, proof)):
        raise ValueError("Actual_27B_runtime_protocol_changed")
    rows, expected_total = values["baselines.json"], 8 if bridge else 64
    if (
        type(rows) is not list
        or len(rows) != expected_total
        or values["responses.json"] != []
        or type(receipt.get("baseline_rows")) is not int
        or receipt["baseline_rows"] != expected_total
        or type(receipt.get("intervention_rows")) is not int
        or receipt["intervention_rows"] != 0
    ):
        raise ValueError("Whole_27B_generation_matrix_required")
    states = torch.load(
        run / "artifacts/off_prefill_states.pt", map_location="cpu", weights_only=True
    )
    identity = torch.load(
        run / "artifacts/identity_states.pt", map_location="cpu", weights_only=True
    )
    lookup = {c["case_id"]: c for c in cases}
    if (
        type(states) is not dict
        or set(states) != set(lookup)
        or type(identity) is not dict
        or set(identity) != (set(lookup) if bridge else set())
        or type(values["prompt_token_ids.json"]) is not dict
        or len(values["prompt_token_ids.json"]) != expected_total
    ):
        raise ValueError("Exact_native_OFF_prefill_and_prompt_inventory_required")
    seen = set()
    for row in rows:
        if (
            type(row) is not dict
            or row.get("case_id") not in lookup
            or type(row.get("enable_thinking")) is not bool
        ):
            raise ValueError("Typed_27B_case_mode_required")
        cid, thinking = row["case_id"], row["enable_thinking"]
        arm = row.get("arm") if bridge else None
        key = cid, arm if bridge else thinking
        if key in seen or (
            bridge and (thinking is not False or arm not in ("baseline", "identity"))
        ):
            raise ValueError("Duplicate_or_unknown_27B_condition")
        seen.add(key)
        prompt_map = values["prompt_token_ids.json"]
        if bridge:
            own = states if arm == "baseline" else identity
            prompt_map = {cid + "::OFF": prompt_map.get(cid + "::" + arm)}
        else:
            own = states
        audit_row(row, lookup[cid], own, prompt_map)
        if bridge:
            case = lookup[cid]
            if (
                row.get("source_continuity_matched") is not True
                or not probe.bridge_matches(
                    row, case, own[cid][55], row.get("source_first_token_logits")
                )
                or any(
                    not torch.equal(states[cid][layer], identity[cid][layer])
                    for layer in probe.LAYERS
                )
            ):
                raise ValueError("Original_source_prefix_h0_raw_first_logits_or_identity_failed")
    expected = (
        {(cid, arm) for cid in lookup for arm in ("baseline", "identity")}
        if bridge
        else {(cid, thinking) for cid in lookup for thinking in (False, True)}
    )
    if seen != expected:
        raise ValueError("Full_unique_typed_27B_condition_matrix_required")
    if bridge:
        pair_rows = {(row["case_id"], row["arm"]): row for row in rows}
        if any(
            not probe.own_identity_matches(
                pair_rows[cid, "baseline"], pair_rows[cid, "identity"], states[cid], identity[cid]
            )
            for cid in lookup
        ):
            raise ValueError("New_native_identity_generated_IDs_EOS_raw_or_states_changed")
    progress = values["progress.json"]
    expected_progress = {
        "stage": "complete",
        "completed": expected_total,
        "total": expected_total,
        "complete": True,
        "failed": False,
        "n_baselines": expected_total,
        "n_responses": 0,
        "off_captured_cases": 4 if bridge else 32,
    }
    elapsed = progress.get("elapsed_seconds")
    if (
        any(not typed_equal(progress.get(k), v) for k, v in expected_progress.items())
        or type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError("Whole_typed_27B_progress_required")
    summary = (
        bridge_summary(rows, complete=True, source_gate=True)
        if bridge
        else probe.behavior_summary(rows, cases, complete=True)
    )
    if not typed_equal(values["summary.json"], summary):
        raise ValueError("Actual_whole_27B_summary_recount_mismatch")
    marker = "DONE structural 27B screen: " + ("source bridge 8/8" if bridge else "behavior 64/64")
    if marker not in (run / "artifacts/job.log").read_text(encoding="utf8").splitlines():
        raise ValueError("Original_remote_27B_DONE_required")
    preflight = None if bridge else bridge_evidence(root, plan, state)
    return {
        "status": "verified_complete_source_model_continuity_bridge"
        if bridge
        else "verified_complete_27B_structural_screen",
        "job": probe.JOB,
        "run_name": name,
        "run_dir": str(run),
        "chunk": chunk,
        "evaluation_role": probe.BRIDGE_ROLE if bridge else probe.ROLE,
        "model_id": probe.MODEL,
        "summary": summary,
        "model_proof": proof,
        "source_model_continuity_gate": True,
        "source_bridge_evidence": preflight,
        "archive_sha256": receipt["archive_sha256"],
        "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
        "file_sha256": hashes,
        "off_states_sha256": sha256((run / "artifacts/off_prefill_states.pt").read_bytes()),
        "identity_states_sha256": sha256((run / "artifacts/identity_states.pt").read_bytes()),
        "feature_selection_allowed": False,
        "causal_interpretation_allowed": False,
        "independent_final_test": False,
        "source_foils_validated_at_freeze": False,
    }


def analyze_run(run_dir, *, root=ROOT, plan=None, state=None):
    proof = audit_run(run_dir, root=root, plan=plan, state=state)
    summary, bridge = proof["summary"], proof["chunk"] == 0
    result = {
        **proof,
        "layer": None,
        "groups": [] if bridge else summary["groups"],
        "behavior_summary": summary,
        "feature_selection_performed": False,
        "counts": {
            "cases": 4 if bridge else 32,
            "semantic_groups": 2 if bridge else 4,
            "templates": 0 if bridge else 4,
            "baselines": 8 if bridge else 64,
            "generated_responses": 8 if bridge else 64,
            "interventions": 0,
            "truncated": 0 if bridge else summary["truncated"],
            "invalid_numeric": 0 if bridge else summary["invalid_numeric"],
        },
        "signals": {
            "source_model_continuity_gate": 1,
            "behavior_discovery_qualified_pairs": 0
            if bridge
            else summary["qualified_development_pairs"],
            "behavior_discovery_loose_OTHER_pairs": 0
            if bridge
            else summary["loose_OTHER_development_pairs"],
            "reasoning_truncated_cases": 0
            if bridge
            else sum(
                g["labels"].get("truncated", 0) for g in summary["groups"] if g["enable_thinking"]
            ),
            "feature_candidates": 0,
            "causal_rescues": 0,
        },
        "interpretation_limit": probe.LIMITATION,
    }
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_path = Path(state_path) if state_path is not None else root / STATE_PATH
    before, old_state = queue_path.read_bytes(), json.loads(state_path.read_bytes())
    plan = json.loads(before)
    if plan.get("deadline") != old_state.get("deadline"):
        raise ValueError("Queue_and_state_deadline_must_match")
    files, additions = build_inputs(root, plan, old_state)
    proposed = append_only(plan, additions)
    if apply:
        if build_inputs(root, plan, old_state)[0] != files or queue_path.read_bytes() != before:
            raise ValueError("Frozen_source_or_queue_CAS_changed")
        validate_completed_sources_unchanged(
            old_state,
            json.loads(state_path.read_bytes()),
            [{"depends_on": [SOURCE_MAIN, SOURCE_CURVE]}],
        )
        for path, raw in files.items():
            target = root / path
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("Same_name_frozen_27B_input_changed")
        for path, raw in files.items():
            target = root / path
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(raw)
        for chunk in (0, 1, 2, 3):
            validate_provenance_assets(tomllib.loads(files[config_path(chunk)].decode()), root)
        validate_plan(proposed, root)
        validate_completed_sources_unchanged(
            old_state,
            json.loads(state_path.read_bytes()),
            [{"depends_on": [SOURCE_MAIN, SOURCE_CURVE]}],
        )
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
        "behavior_generations": 192,
        "source_bridge_generations": 8,
        "feature_selection_allowed": False,
        "interpretation_limit": probe.LIMITATION,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default=str(ROOT / QUEUE_PATH))
    parser.add_argument("--state", default=str(ROOT / STATE_PATH))
    parser.add_argument("--apply", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if (args.audit_run or args.analyze_run) and args.apply:
        parser.error("Audit/analyze cannot mutate queue or generated inputs")
    state = json.loads(Path(args.state).read_bytes())
    plan = json.loads(Path(args.queue).read_bytes())
    result = (
        audit_run(args.audit_run, plan=plan, state=state)
        if args.audit_run
        else analyze_run(args.analyze_run, plan=plan, state=state)
        if args.analyze_run
        else prepare(args.queue, state_path=args.state, apply=args.apply)
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

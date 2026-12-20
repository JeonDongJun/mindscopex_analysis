"""Frozen, source-audited clean clarification; proposal/audit default to no writes."""

from __future__ import annotations

import argparse
import io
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

    bridge_exit = maybe_bridge_audit(__file__, sys.argv[1:], root=ROOT)
    if bridge_exit is not None:
        raise SystemExit(bridge_exit)

import torch  # noqa: E402

from experiments.jobs import greedy_clean_clarification as clean  # noqa: E402
from experiments.jobs import greedy_counterfactual_behavior as original  # noqa: E402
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
from scripts import append_greedy_counterfactual_behavior_20261006 as parent  # noqa: E402
from scripts import build_greedy_type_screen_20261006 as dataset  # noqa: E402
from scripts.append_greedy_fresh_transfer_20261006 import append_only  # noqa: E402
from scripts.append_greedy_prompt_budget_cross_20261006 import (  # noqa: E402
    sha256,
    typed_equal,
    verified_files,
)
from scripts.build_greedy_research_queue_20261006 import job  # noqa: E402
from scripts.queue_source_guard import validate_completed_sources_unchanged  # noqa: E402

NAME, JOB, ROLE = clean.NAME, clean.JOB, clean.ROLE
CONFIG_PATH = f"experiments/configs/{NAME}.toml"
INVENTORY_PATH = f"experiments/assets/{NAME}_inventory.json"
STATES_PATH = f"experiments/assets/{NAME}_source_states.pt"
JOB_PATH = "experiments/jobs/greedy_clean_clarification.py"
QUEUE_PATH = parent.QUEUE_PATH
STATE_PATH = "results/analysis/greedy_20261006/state.json"
SOURCE_RUN = "results/runs/20261006-152323_research_20261006_greedy_9b_counterfactual_type_screen"
SOURCE_ARCHIVE_SHA = "7e1ef90b06482a79a767f77dd7d3ff26aa3779209de00410cb244c5b77a32ea4"
HELPERS = (
    parent.JOB_PATH,
    parent.LOADER_PATH,
    "src/mindscopex_analysis/pinned_weight_provenance.py",
    "src/mindscopex_analysis/generation.py",
    "src/mindscopex_analysis/generation_patching.py",
    "experiments/jobs/cohort_reasoning_behavior.py",
)
REQUIRED = tuple(
    dict.fromkeys(
        (
            *parent.REQUIRED,
            "cached_source_rows.json",
            "source_evidence.json",
            "sanity_identity.json",
        )
    )
)


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def canonical_frozen_state_bytes(root, recomputed):
    """Preserve frozen bytes only for an EXACT tensor/ZIP match except Torch's ID.

    The non-scientific serialization_id can differ between Windows and Linux.
    No tensor, pickle, inventory, storage or numerical tolerance is relaxed.
    Once applied on either platform, the original raw SHA/config stays frozen.
    """
    path = Path(root) / STATES_PATH
    if not path.exists():
        return recomputed
    frozen = path.read_bytes()
    if frozen == recomputed:
        return frozen
    left = torch.load(io.BytesIO(frozen), weights_only=True, map_location="cpu")
    right = torch.load(io.BytesIO(recomputed), weights_only=True, map_location="cpu")
    if (
        not isinstance(left, dict)
        or not isinstance(right, dict)
        or len(left) != 32
        or set(left) != set(right)
    ):
        raise ValueError("Canonical_source_state_case_inventory_changed")
    for case_id, expected in right.items():
        actual = left[case_id]
        if (
            type(case_id) is not str
            or not isinstance(actual, dict)
            or not isinstance(expected, dict)
            or set(actual) != set(clean.LAYERS)
            or set(expected) != set(clean.LAYERS)
            or any(type(layer) is not int for layer in actual)
        ):
            raise ValueError("Canonical_source_state_layer_inventory_changed")
        for layer in clean.LAYERS:
            first, second = actual[layer], expected[layer]
            if (
                not torch.is_tensor(first)
                or not torch.is_tensor(second)
                or first.dtype != second.dtype
                or first.dtype != torch.bfloat16
                or tuple(first.shape) != tuple(second.shape)
                or tuple(first.shape) != (4096,)
                or first.layout != second.layout
                or not bool(torch.isfinite(first).all())
                or not bool(torch.isfinite(second).all())
                or not torch.equal(first, second)
                or original.tensor_sha256(first) != original.tensor_sha256(second)
            ):
                raise ValueError("Canonical_source_state_exact_coordinates_changed")
    with zipfile.ZipFile(io.BytesIO(frozen)) as old, zipfile.ZipFile(io.BytesIO(recomputed)) as new:
        names, new_names = old.namelist(), new.namelist()
        metadata = "archive/.data/serialization_id"
        if (
            len(names) != len(set(names))
            or len(new_names) != len(set(new_names))
            or set(names) != set(new_names)
            or old.testzip() is not None
            or new.testzip() is not None
            or metadata not in names
        ):
            raise ValueError("Canonical_source_state_serialization_structure_changed")
        for name in names:
            if name != metadata and old.read(name) != new.read(name):
                raise ValueError("Only_Torch_serialization_id_may_differ")
    return frozen


def source_inputs(root, plan, state):
    root = Path(root).resolve()
    source_entry = next((j for j in plan["jobs"] if j["id"] == parent.NAME), None)
    prior = state.get("jobs", {}).get(parent.NAME, {})
    run = root / SOURCE_RUN
    paths = {str(run).replace("\\", "/"), "/mnt/d/dev/colab/" + SOURCE_RUN}
    if (
        source_entry is None
        or prior.get("status") != "succeeded"
        or prior.get("fingerprint") != fingerprint(source_entry)
        or prior.get("config") != source_entry["config"]
        or str(prior.get("run_dir")).replace("\\", "/") not in paths
        or (run / "config.toml").read_bytes() != (root / source_entry["config"]).read_bytes()
    ):
        raise ValueError("Exact_succeeded_source136_identity_required")
    proof = parent.audit_run(run, root=root)
    values, hashes, receipt = verified_files(run, parent.REQUIRED)
    if receipt["archive_sha256"] != SOURCE_ARCHIVE_SHA:
        raise ValueError("Frozen_source136_FULL_archive_changed")
    helper_hashes = {}
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Source136_code_archive_CRC_or_duplicates")
        for path in HELPERS:
            if (
                archive.namelist().count(path) != 1
                or archive.read(path) != (root / path).read_bytes()
            ):
                raise ValueError("Source_generation_helper_or_loader_changed")
            helper_hashes[path] = sha256(archive.read(path))
    source_cases = values["case_metadata.json"]
    cases = clean.make_cases(source_cases)
    chosen = {c["case_id"] for c in source_cases if c["split"] == "discovery"}
    cached = [r for r in values["baselines.json"] if r["case_id"] in chosen]
    all_states = torch.load(
        run / "artifacts/off_prefill_states.pt", weights_only=True, map_location="cpu"
    )
    selected_states = {identifier: all_states[identifier] for identifier in sorted(chosen)}
    stream = io.BytesIO()
    torch.save(selected_states, stream)
    inventory = {
        "evaluation_role": ROLE,
        "cases": cases,
        "original_DISC_cases": [c for c in source_cases if c["split"] == "discovery"],
        "cached_source_rows": cached,
        "source_model_proof": values["model_proof.json"],
        "source_evidence": {
            "source_job_id": parent.NAME,
            "source_job_fingerprint": prior["fingerprint"],
            "source_run_directory": SOURCE_RUN,
            "source_archive_sha256": receipt["archive_sha256"],
            "source_zip_sha256": sha256((run / "source.zip").read_bytes()),
            "source_submitted_config_sha256": sha256((run / "config.toml").read_bytes()),
            "source_collection_receipt_sha256": sha256(
                (run / "collection_receipt.json").read_bytes()
            ),
            "source_file_sha256": hashes,
            "source_helper_sha256": helper_hashes,
            "source_status": "succeeded",
            "source_generated_responses": 136,
            "source_off_states_sha256": proof["off_states_sha256"],
            "selected_DISC_pairs": 16,
            "cached_response_rows": 64,
            "old_trap_ON_regenerated": False,
            "source_raw68_asset_sha256": parent.ASSET_SHA,
        },
        "candidate_selection_split": "discovery",
        "rewrites_per_clean": 1,
        "rewrite_selection_was_posthoc_development": True,
        "optimization_after_new_responses_allowed": False,
        "independent_final_test": False,
        "interpretation_limit": clean.LIMITATION,
    }
    validate_inventory(inventory)
    return inventory, canonical_frozen_state_bytes(root, stream.getvalue())


def mathematical_reference(case):
    f, template = case["facts"], case["template_id"]
    if template == "percentage_base":
        return dataset.percentage_reference(
            f["initial_dollars"], f["percentage"], second_base=f["second_base"]
        )
    if template == "worker_apiece":
        return dataset.worker_reference(
            f["machines"],
            f["per_machine_widgets"],
            f["minutes"],
            f["target_machines"],
            f["target_total_widgets"],
        )
    if template == "race_target":
        return dataset.race_reference(f["initial_other_rank"], target=f["question_target"])
    if template == "quoted_listener":
        return dataset.listener_reference(
            f["listener_Owen_before"], f["speaker_Sara_before"], f["speaker_to_Eli_transfer"]
        )
    if template == "cat_initial_state":
        return dataset.cat_reference(
            f["poison_release_percent"], initially_alive=f["initially_alive"]
        )
    if template == "race_later_event":
        return dataset.chain_reference(f["Mira_initial_rank"])
    if template == "calendar_quantifier":
        return dataset.calendar_reference(
            f["reference_year_is_metadata_not_prompt"], f["comparison"], f["days"]
        )
    if template == "river_capacity":
        return dataset.river_reference(f["cargo_capacity"])
    raise ValueError("Unknown_mathematical_template")


def validate_inventory(inventory):
    if not isinstance(inventory, dict) or inventory.get("evaluation_role") != ROLE:
        raise ValueError("Clarification_development_role_required")
    source = inventory["original_DISC_cases"]
    if not typed_equal(inventory["cases"], clean.make_cases(source)):
        raise ValueError("All_16_exact_fact_preserving_rewrites_required")
    cached = inventory["cached_source_rows"]
    expected_keys = {(c["case_id"], mode) for c in source for mode in (False, True)}
    if (
        len(cached) != 64
        or len(expected_keys) != 64
        or {(r["case_id"], r["enable_thinking"]) for r in cached} != expected_keys
    ):
        raise ValueError("All_64_original_DISC_cache_rows_required")
    for case in source:
        ref = mathematical_reference(case)
        if (
            ref["correct"]["numeric_label"] != case["correct_answer"]
            or ref["foil"]["numeric_label"] != case["lure_answer"]
        ):
            raise ValueError("Original_fact_gold_or_foil_reference_mismatch")
    for key, value in {
        "candidate_selection_split": "discovery",
        "rewrites_per_clean": 1,
        "rewrite_selection_was_posthoc_development": True,
        "optimization_after_new_responses_allowed": False,
        "independent_final_test": False,
    }.items():
        if not typed_equal(inventory.get(key), value):
            raise ValueError("Clarification_frozen_development_policy_required")
    original.validate_model_proof(inventory["source_model_proof"])


def config_recipe(inventory, states_bytes, *, root=ROOT):
    config = {
        "run": {"name": NAME, "job": JOB},
        "model": {
            "id": parent.MODEL,
            "revision": parent.REVISION,
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": dataset.MAIN_SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 4096,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": INVENTORY_PATH,
            "source_states_path": STATES_PATH,
            "layers": list(clean.LAYERS),
        },
        "diagnostic": {
            "evaluation_role": ROLE,
            "feature_selection_allowed": False,
            "automatic_sae_discovery_gate_allowed": False,
            "causal_interpretation_allowed": False,
            "independent_final_test": False,
        },
        "provenance": {
            "cohort_path": INVENTORY_PATH,
            "cohort_sha256": sha256(encoded(inventory)),
            "source_states_sha256": sha256(states_bytes),
            "model_config_sha256": parent.CONFIG_SHA,
            "job_source_sha256": sha256((Path(root) / JOB_PATH).read_bytes()),
            "model_loader_source_sha256": sha256((Path(root) / parent.LOADER_PATH).read_bytes()),
            "evaluation_role": ROLE,
        },
        "colab": {"gpu": "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }
    return config


def runtime_recipe(config, proof):
    return {
        "model_id": parent.MODEL,
        "revision": parent.REVISION,
        "model_config_sha256": parent.CONFIG_SHA,
        "model_proof": proof,
        "head_dtype": "torch.bfloat16",
        "model_training": False,
        "layers": list(clean.LAYERS),
        "hidden_width": 4096,
        "block_path": original.BLOCK,
        "modes": [False, True],
        "seeds": [42],
        "non_thinking_max_new_tokens": 64,
        "thinking_max_new_tokens": 4096,
        "max_retries": 0,
        "use_cache": True,
        "actual_prefill_inside_generate": True,
        "additional_standalone_forward": False,
        "source_model_proof_identity_passed": True,
        "job_source_sha256": config["provenance"]["job_source_sha256"],
        "model_loader_source_sha256": config["provenance"]["model_loader_source_sha256"],
    }


def build_inputs(root=ROOT, plan=None, state=None, *, state_path=None):
    root = Path(root).resolve()
    plan = plan if plan is not None else json.loads((root / QUEUE_PATH).read_bytes())
    state = (
        state
        if state is not None
        else json.loads(
            Path(state_path if state_path is not None else root / STATE_PATH).read_bytes()
        )
    )
    inventory, states = source_inputs(root, plan, state)
    config = config_recipe(inventory, states, root=root)
    content = "# One frozen DEV rewrite per original DISCOVERY clean item.\n" + "".join(
        f"[{section}]\n"
        + "".join(k + " = " + parent.toml_value(v) + "\n" for k, v in values.items())
        + "\n"
        for section, values in config.items()
    )
    if not typed_equal(tomllib.loads(content), config):
        raise ValueError("Frozen_TOML_typed_roundtrip_mismatch")
    files = {INVENTORY_PATH: encoded(inventory), STATES_PATH: states, CONFIG_PATH: content.encode()}
    for path, raw in files.items():
        if (root / path).exists() and (root / path).read_bytes() != raw:
            raise ValueError("Existing_same_name_input_changed")
    addition = job(
        NAME,
        CONFIG_PATH,
        "Clarify all 16 DISC clean items once; preserve cached traps.",
        timeout=5400,
    )
    addition.update(
        depends_on=[parent.NAME],
        max_attempts=1,
        min_remaining_seconds=900,
        evaluation_role=ROLE,
        expected_generations=48,
        expected_off_state_captures=32,
        feature_selection_allowed=False,
        independent_final_test=False,
        analysis=[
            {
                "argv": ["{python}", "scripts/" + Path(__file__).name, option, "{run_dir}"],
                "timeout_seconds": 240,
            }
            for option in ("--audit-run", "--analyze-run")
        ],
    )
    return files, [addition]


def prepare(queue_path, *, root=ROOT, state_path=None, apply=False):
    root, queue_path = Path(root).resolve(), Path(queue_path)
    state_file = Path(state_path) if state_path is not None else root / STATE_PATH
    before = queue_path.read_bytes()
    plan, state = json.loads(before), json.loads(state_file.read_bytes())
    files, additions = build_inputs(root, plan, state)
    proposed = append_only(plan, additions)
    if apply:
        after = json.loads(state_file.read_bytes())
        validate_completed_sources_unchanged(state, after, additions)
        if build_inputs(root, plan, after)[0] != files or queue_path.read_bytes() != before:
            raise ValueError("Source_or_queue_changed_during_proposal")
        for path, raw in files.items():
            target = root / path
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(raw)
            elif target.read_bytes() != raw:
                raise ValueError("Frozen_inputs_changed_before_apply")
        validate_provenance_assets(tomllib.loads(files[CONFIG_PATH].decode()), root)
        validate_plan(proposed, root)
        if queue_path.read_bytes() != before:
            raise ValueError("Queue_CAS_failed")
        validate_completed_sources_unchanged(state, json.loads(state_file.read_bytes()), additions)
        atomic_json(queue_path, proposed)
    return {
        "applied": apply,
        "proposed_files": len(files),
        "new_jobs": additions,
        "previous_jobs": len(plan["jobs"]),
        "resulting_jobs": len(proposed["jobs"]),
        "interpretation_limit": clean.LIMITATION,
    }


def audit_row(row, case, thinking, own_states, prompt_map):
    """Recompute strict completion/answer labels from raw, retain wrong/truncated outputs."""
    if any(not typed_equal(row.get(k), v) for k, v in case.items()):
        raise ValueError("Frozen_actual_question_facts_gold_or_split_changed")
    if type(row.get("enable_thinking")) is not bool or row["enable_thinking"] is not thinking:
        raise ValueError("Actual_mode_mismatch")
    policy = original.policy(thinking)
    ids, generated, eos = (
        row.get(k) for k in ("prompt_token_ids", "generated_token_ids", "eos_token_ids")
    )
    multimodal = row.get("multimodal_text_content")
    if type(multimodal) is not bool:
        raise ValueError("Native_chat_content_mode_required")
    messages = [
        {"role": role, "content": [{"type": "text", "text": text}] if multimodal else text}
        for role, text in (("system", dataset.MAIN_SYSTEM), ("user", case["prompt"]))
    ]
    if (
        not all(parent.integers(v) for v in (ids, generated, eos))
        or len(eos) != len(set(eos))
        or any(t in eos for t in generated[:-1])
        or len(generated) > policy["max_new_tokens"]
        or not typed_equal(row.get("effective_generation_policy"), policy)
        or not typed_equal(row.get("chat_template_messages"), messages)
        or row.get("legacy_textual_thinking_fallback_used") is not False
        or row.get("model_id") != parent.MODEL
        or not typed_equal(row.get("seed"), 42)
        or row.get("generation_reused_noop") is not False
        or row.get("use_cache") is not True
        or not typed_equal(row.get("max_retries"), 0)
        or not typed_equal(row.get("generation_attempts"), 1)
        or row.get("retry_reasons") != []
        or row.get("attempt_history") != []
        or not typed_equal(prompt_map.get(case["case_id"] + ("::ON" if thinking else "::OFF")), ids)
    ):
        raise ValueError("Actual_token_native_chat_or_greedy_policy_mismatch")
    ended = generated[-1] in eos
    truncated = len(generated) >= policy["max_new_tokens"] and not ended
    decoded = row.get("decoded_generated_text")
    if type(decoded) is not str:
        raise ValueError("Actual_decoded_string_required")
    synth = thinking and "<think>" not in decoded
    raw = "<think>\n" + decoded if synth else decoded
    reasoning, answer = split_qwen_thinking(raw)
    elapsed, count = row.get("elapsed_seconds"), row.get("reasoning_tokens")
    if (
        type(elapsed) not in (int, float)
        or not math.isfinite(elapsed)
        or elapsed < 0
        or type(count) is not int
        or not 0 <= count <= len(generated)
        or (not thinking and count != 0)
    ):
        raise ValueError("Typed_time_or_reasoning_count_required")
    lure_case = LureCase(
        case["case_id"],
        case["primary_type"],
        case["prompt"],
        case["correct_answer"],
        case["lure_answer"],
    )
    response = QwenTextResponse(
        model_id=parent.MODEL,
        case_id=case["case_id"],
        family=case["primary_type"],
        enable_thinking=thinking,
        prompt=case["prompt"],
        correct_answer=case["correct_answer"],
        lure_answer=case["lure_answer"],
        raw_text=raw,
        thinking=reasoning,
        answer=answer,
        answer_label=classify_lure_answer(answer, lure_case),
        input_tokens=len(ids),
        output_tokens=len(generated),
        elapsed_seconds=elapsed,
        seed=42,
        hit_max_tokens=truncated,
        reasoning_tokens=count,
    )
    rescored = json.loads(json.dumps(numeric_behavior_row(response)))
    observed = rescored["valid_complete_answer"] and rescored["answer_label"] == "lure"
    if (
        any(not typed_equal(row.get(k), v) for k, v in rescored.items())
        or row.get("ended_with_eos") is not ended
        or row.get("thinking_open_tag_synthesized_from_prompt") is not synth
        or row.get("hypothesized_foil_observed_this_run") is not observed
        or row.get("behavior_label")
        != ("hypothesized_foil" if observed else rescored["answer_label"])
        or row.get("target_type") != case["primary_type"]
    ):
        raise ValueError("Strict_raw_numeric_or_completion_label_mismatch")
    layers, calls, hashes = [], {}, {}
    if not thinking:
        if not isinstance(own_states, dict) or set(own_states) != set(clean.LAYERS):
            raise ValueError("Four_actual_OFF_states_required")
        for layer, vector in own_states.items():
            if (
                type(layer) is not int
                or not torch.is_tensor(vector)
                or vector.dtype != torch.bfloat16
                or tuple(vector.shape) != (4096,)
                or not bool(torch.isfinite(vector).all())
            ):
                raise ValueError("Actual_BF16_state_shape_or_finiteness_mismatch")
            hashes[str(layer)] = original.tensor_sha256(vector)
        layers, calls = list(clean.LAYERS), {str(layer): 1 for layer in clean.LAYERS}
    if (
        not typed_equal(row.get("captured_layers"), layers)
        or not typed_equal(row.get("prefill_calls"), calls)
        or not typed_equal(row.get("prefill_state_sha256"), hashes)
    ):
        raise ValueError("Actual_prefill_layer_call_or_SHA_mismatch")


def audit_run(run_dir, *, root=ROOT, plan=None, state=None, state_path=None):
    run, root = Path(run_dir).resolve(), Path(root).resolve()
    files, _ = build_inputs(root, plan, state, state_path=state_path)
    inventory = json.loads(files[INVENTORY_PATH])
    config = tomllib.loads(files[CONFIG_PATH].decode())
    values, hashes, receipt = verified_files(run, REQUIRED)
    with zipfile.ZipFile(run / "artifacts.zip") as completed:
        log = completed.read("job.log").decode()
    done = "DONE clean clarification: 48 actual generations, 16 frozen clean rewrites"
    if done not in {line.strip() for line in log.splitlines()}:
        raise ValueError("Genuine_remote_clean_clarification_DONE_required")
    manifest = values["artifact_manifest.json"]
    if (
        manifest.get("run_name") != NAME
        or manifest.get("job") != JOB
        or manifest.get("remote_run_dir") != "/content/mindscopex_artifacts/" + NAME
        or (run / "config.toml").read_bytes() != files[CONFIG_PATH]
    ):
        raise ValueError("Exact_remote_run_or_submitted_config_changed")
    with zipfile.ZipFile(run / "source.zip") as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Target_source_archive_CRC_or_duplicate_failure")
        for path, raw in files.items():
            if archive.namelist().count(path) != 1 or archive.read(path) != raw:
                raise ValueError("Target_uploaded_frozen_input_changed")
        code = {
            JOB_PATH: config["provenance"]["job_source_sha256"],
            **inventory["source_evidence"]["source_helper_sha256"],
        }
        for path, digest in code.items():
            if archive.namelist().count(path) != 1 or sha256(archive.read(path)) != digest:
                raise ValueError("Uploaded_generation_or_loader_code_changed")
    for name, expected in (
        ("config_snapshot.json", config),
        ("cohort.json", inventory),
        ("case_metadata.json", inventory["cases"]),
        ("cached_source_rows.json", inventory["cached_source_rows"]),
        ("source_evidence.json", inventory["source_evidence"]),
        ("model_proof.json", inventory["source_model_proof"]),
        ("runtime.json", runtime_recipe(config, inventory["source_model_proof"])),
    ):
        if not typed_equal(values[name], expected):
            raise ValueError("Frozen_target_source_proof_or_runtime_changed")
    if (run / "artifacts/frozen_source_states.pt").read_bytes() != files[STATES_PATH]:
        raise ValueError("Frozen_source_OFF_tensor_bytes_changed")
    anchors = torch.load(io.BytesIO(files[STATES_PATH]), weights_only=True, map_location="cpu")
    states = torch.load(
        run / "artifacts/off_prefill_states.pt", weights_only=True, map_location="cpu"
    )
    rows, cases = values["baselines.json"], inventory["cases"]
    expected = {(c["case_id"], False) for c in cases} | {(c["case_id"], True) for c in cases[16:]}
    if (
        not isinstance(rows, list)
        or len(rows) != 48
        or values["responses.json"] != []
        or not typed_equal(receipt.get("baseline_rows"), 48)
        or not typed_equal(receipt.get("intervention_rows"), 0)
        or not isinstance(states, dict)
        or set(states) != {c["case_id"] for c in cases}
        or not isinstance(values["prompt_token_ids.json"], dict)
        or len(values["prompt_token_ids.json"]) != 48
    ):
        raise ValueError("All_48_actual_and_32_OFF_capture_denominators_required")
    seen, identities = set(), []
    case_map = {c["case_id"]: c for c in cases}
    old = {(r["case_id"], r["enable_thinking"]): r for r in inventory["cached_source_rows"]}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("enable_thinking")) is not bool:
            raise ValueError("Typed_actual_case_mode_row_required")
        key = (row.get("case_id"), row["enable_thinking"])
        if key not in expected or key in seen:
            raise ValueError("Duplicate_foreign_or_cached_trap_ON_actual_row")
        seen.add(key)
        case = case_map[key[0]]
        phase = (
            "trap_OFF_sanity" if index < 16 else "new_clean_OFF" if index < 32 else "new_clean_ON"
        )
        if row.get("clarification_phase") != phase or (key[1] is (phase != "new_clean_ON")):
            raise ValueError("Actual_phase_order_or_mode_changed")
        audit_row(row, case, key[1], states.get(key[0]), values["prompt_token_ids.json"])
        if phase == "trap_OFF_sanity":
            identities.append(clean.sanity_identity(row, old[key], states[key[0]], anchors[key[0]]))
    if (
        seen != expected
        or not typed_equal(values["sanity_identity.json"], identities)
        or len(identities) != 16
        or not all(i["passed"] is True for i in identities)
    ):
        raise ValueError("Exact_source_trap_prompt_raw_IDS_and_four_h0_sanity_failed")
    for key, value in {
        "stage": "complete",
        "completed": 48,
        "total": 48,
        "complete": True,
        "failed": False,
        "n_baselines": 48,
        "n_responses": 0,
        "off_captured_cases": 32,
    }.items():
        if not typed_equal(values["progress.json"].get(key), value):
            raise ValueError("Typed_full_progress_denominator_mismatch")
    elapsed = values["progress.json"].get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Typed_finite_elapsed_required")
    summary = clean.summary(rows, inventory["cached_source_rows"], cases, identities, complete=True)
    if not typed_equal(values["summary.json"], summary):
        raise ValueError("Recomputed_all_condition_summary_mismatch")
    return {
        "job": JOB,
        "run_name": NAME,
        "evaluation_role": ROLE,
        "status": "verified_complete_posthoc_development_clean_clarification",
        "source_identity_sanity_passed": True,
        "summary": summary,
        "archive_sha256": receipt["archive_sha256"],
        "file_sha256": hashes,
        "source_evidence": inventory["source_evidence"],
        "independent_final_test": False,
        "feature_selection_allowed": False,
        "interpretation_limit": clean.LIMITATION,
    }


def analyze_run(run_dir, **kwargs):
    proof = audit_run(run_dir, **kwargs)
    summary = proof["summary"]
    result = {
        **proof,
        "run_dir": str(Path(run_dir).resolve()),
        "layer": None,
        "groups": summary["groups"],
        "behavior_summary": summary,
        "counts": {
            "cases": 32,
            "new_clean_questions": 16,
            "semantic_groups": 7,
            "templates": 8,
            "baselines": 48,
            "interventions": 0,
            "generated_responses": 48,
            "cached_response_rows": 64,
            "truncated": summary["truncated"],
            "invalid_numeric": summary["invalid_numeric"],
        },
        "signals": {
            "behavior_discovery_qualified_pairs": summary["qualified_development_pairs"],
            "behavior_discovery_loose_OTHER_pairs": summary["loose_OTHER_development_pairs"],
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
    parser.add_argument("--state-path")
    parser.add_argument("--apply", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--audit-run")
    actions.add_argument("--analyze-run")
    args = parser.parse_args()
    if args.apply and (args.audit_run or args.analyze_run):
        parser.error("Audit/analyze cannot apply the queue")
    if args.audit_run:
        result = audit_run(args.audit_run, state_path=args.state_path)
    elif args.analyze_run:
        result = analyze_run(args.analyze_run, state_path=args.state_path)
    else:
        result = prepare(args.queue, state_path=args.state_path, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

"""Compare numeric free-answer behavior on the same grouped trap/clean cohort.

Reasoning-on answers are scored from the complete parsed final answer, never a
number found inside reasoning. Truncated and invalid responses retain separate
outcomes. This job generates behavior only: no SAE or model intervention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    numeric_controls,
    strict_numeric_label,
    strict_numeric_output,
)
from experiments.jobs.sae_type_intervention import cohort_cases, load_cohort  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    qwen_recommended_sampling_kwargs,
)
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)

DEFAULT_SYSTEM_PROMPT = (
    "Give the final answer as exactly one number. "
    "Do not include units, words, labels, or explanation in the final answer."
)


def write_json(path, value, *, replace_attempts=6):
    """Commit a complete JSON file, never truncate the previous checkpoint.

    Kept local to this job: a short sharing violation retry is useful on Drive
    mounts and Windows, but must not change unrelated experiment writers.
    """
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(replace_attempts):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt + 1 == replace_attempts:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def effective_generation_policy(gen):
    """Greedy means no sampler, one beam and one recorded seed, not temperature=0."""
    do_sample = gen.get("do_sample", True)
    num_beams = gen.get("num_beams", 1)
    if type(do_sample) is not bool:
        raise ValueError("generation.do_sample must be an explicit boolean")
    if type(num_beams) is not int or num_beams != 1:
        raise ValueError("Only generation.num_beams = 1 is supported")
    if not do_sample and len(gen["seeds"]) != 1:
        raise ValueError("Greedy decoding requires exactly one seed; repeats add no evidence")
    if "temperature" in gen and (
        type(gen["temperature"]) not in {int, float}
        or gen["temperature"] != (1.0 if do_sample else 0.0)
    ):
        raise ValueError("temperature is a declaration only: sampling=1.0, greedy=0.0")
    return {
        "do_sample": do_sample,
        "num_beams": num_beams,
        "decoding": "sampling" if do_sample else "greedy",
        "temperature": 1.0 if do_sample else None,
        "sampling_parameters": "qwen_recommended_mode_defaults" if do_sample else None,
    }


def execution_settings(config):
    """Only scientifically relevant settings; run names and resume paths differ."""
    gen = table(config, "generation")
    modes = gen.get("enable_thinking", False)
    modes = modes if isinstance(modes, list) else [modes]
    default_budget = int(gen["max_new_tokens"])
    policy = effective_generation_policy(gen)
    return {
        "model": table(config, "model"),
        "seeds": [int(seed) for seed in gen["seeds"]],
        "modes": modes,
        "budgets": {
            str(mode): int(gen.get(
                "thinking_max_new_tokens" if mode else "non_thinking_max_new_tokens",
                default_budget,
            )) for mode in modes
        },
        "system_prompt": str(gen.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
        "sampling": ("qwen_recommended_sampling_kwargs;do_sample=True" if policy["do_sample"]
                     else "greedy;do_sample=False;num_beams=1"),
        "effective_generation_policy": policy,
        "scoring": "off_whole_raw_numeric_on_whole_parsed_final_numeric_v1",
    }


def requested_response_keys(config, cases, selection=None):
    """Optionally retry exact truncated attempts, not already-finished seeds."""
    settings = execution_settings(config)
    allowed = {(case.case_id, mode, seed) for case in cases
               for mode in settings["modes"] for seed in settings["seeds"]}
    if not isinstance(selection, dict) or "attempt_keys" not in selection:
        return allowed
    attempts = selection["attempt_keys"]
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("attempt_keys must be a unique nonempty list")
    keys = [completed_key(row) for row in attempts]
    if len(set(keys)) != len(keys) or not set(keys) <= allowed:
        raise ValueError("attempt_keys contains duplicate or unconfigured attempts")
    if {key[0] for key in keys} != {case.case_id for case in cases}:
        raise ValueError("case_ids and attempt_keys must refer to the same cases")
    return set(keys)


def checkpoint_manifest(config, cases, metadata, requested=None):
    identity = {
        "settings": execution_settings(config),
        "cases": [
            {
                "case_id": case.case_id,
                "prompt": case.prompt,
                "correct_answer": case.correct_answer,
                "lure_answer": case.lure_answer,
                "metadata": metadata[case.case_id],
            } for case in cases
        ],
        "attempt_keys": [list(key) for key in sorted(
            requested if requested is not None else requested_response_keys(config, cases)
        )],
    }
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"schema_version": 1, "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
            "identity": identity}


def checkpoint_manifest_matches(saved, manifest):
    """Old sampled checkpoints remain resumable; never reinterpret them as greedy."""
    if saved == manifest:
        return True
    policy = manifest["identity"]["settings"]["effective_generation_policy"]
    if not policy["do_sample"]:
        return False
    legacy_identity = json.loads(json.dumps(manifest["identity"]))
    legacy_identity["settings"].pop("effective_generation_policy")
    encoded = json.dumps(legacy_identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    legacy = {"schema_version": 1, "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
              "identity": legacy_identity}
    return saved == legacy


def completed_key(row):
    """Reject booleans disguised as seeds and integers disguised as modes."""
    if (not isinstance(row, dict) or not isinstance(row.get("case_id"), str)
            or type(row.get("enable_thinking")) is not bool
            or type(row.get("seed")) is not int):
        raise ValueError("Checkpoint row needs a case_id, boolean mode, and integer seed")
    return row["case_id"], row["enable_thinking"], row["seed"]


def validate_checkpoint_rows(rows, config, cases, metadata, requested=None):
    """Every saved attempt (including invalid/truncated) is a completed key."""
    if not isinstance(rows, list):
        raise ValueError("baselines.json must contain a list of completed responses")
    settings = execution_settings(config)
    policy = settings["effective_generation_policy"]
    by_id = {case.case_id: case for case in cases}
    allowed = requested if requested is not None else requested_response_keys(config, cases)
    completed = set()
    statuses = {"completed", "truncated", "invalid_protocol", "invalid_format"}
    for row in rows:
        key = completed_key(row)
        if key in completed:
            raise ValueError(f"Duplicate completed response key: {key}")
        if key not in allowed:
            raise ValueError(f"Unexpected completed response key: {key}")
        case = by_id[key[0]]
        expected = {"model_id": str(table(config, "model")["id"]),
                    "prompt": case.prompt, "correct_answer": case.correct_answer,
                    "lure_answer": case.lure_answer,
                    "token_budget": settings["budgets"][str(key[1])]}
        expected.update({field: metadata[key[0]][field] for field in (
            "pair_id", "target_type", "semantic_group", "split", "condition", "dataset")})
        mismatched = [field for field, value in expected.items() if row.get(field) != value]
        if mismatched:
            raise ValueError(f"Checkpoint identity mismatch for {key}: {mismatched}")
        saved_policy = row.get("effective_generation_policy")
        if saved_policy != policy and (saved_policy is not None or not policy["do_sample"]):
            raise ValueError(f"Checkpoint decoding policy mismatch for {key}")
        status = row.get("scoring_status")
        if status not in statuses or type(row.get("valid_complete_answer")) is not bool:
            raise ValueError(f"Incomplete scoring record for {key}")
        label = row.get("answer_label")
        expected_labels = ({"correct", "lure", "other"} if status == "completed"
                           else {"truncated"} if status == "truncated" else {"invalid"})
        if label not in expected_labels or row["valid_complete_answer"] != (status == "completed"):
            raise ValueError(f"Inconsistent scoring record for {key}")
        for field in ("elapsed_seconds", "input_tokens", "output_tokens"):
            value = row.get(field)
            if type(value) not in {int, float} or not 0 <= value < float("inf"):
                raise ValueError(f"Invalid checkpoint timing/count {field} for {key}")
        if not isinstance(row.get("raw_text"), str):
            raise ValueError(f"Missing generated text for {key}")
        if row.get("mode") != ("thinking" if key[1] else "non_thinking"):
            raise ValueError(f"Checkpoint mode string disagrees with its completed key: {key}")
        if (type(row.get("strict_numeric_output")) is not bool
                or type(row.get("hit_max_tokens")) is not bool
                or "reasoning_tokens" not in row):
            raise ValueError(f"Incomplete protocol/timing fields for {key}")
        if row["hit_max_tokens"] != (status == "truncated"):
            raise ValueError(f"Checkpoint truncation label disagrees with budget status: {key}")
        completed.add(key)
    return completed


def restore_checkpoint(source, config, cases, metadata, manifest, requested=None):
    """Validate before any write or GPU load; support documented legacy files."""
    source = Path(source)
    baseline_path = source / "baselines.json"
    if not baseline_path.exists():
        if any((source / name).exists() for name in
               ("checkpoint_manifest.json", "config_snapshot.json", "summary.json")):
            raise ValueError(
                f"Resume directory has experiment records but no baselines.json: {source}"
            )
        return [], set(), None
    manifest_path = source / "checkpoint_manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not checkpoint_manifest_matches(saved, manifest):
            raise ValueError("Resume checkpoint settings or selected case identities changed")
    else:
        # Older runs saved baselines but no completion manifest. Check the old
        # configuration and full selected prompt inventory, not merely row IDs.
        old_config = json.loads((source / "config_snapshot.json").read_text(encoding="utf-8"))
        if execution_settings(old_config) != execution_settings(config):
            raise ValueError("Legacy resume generation/model settings changed")
        old_cohort = json.loads((source / "cohort.json").read_text(encoding="utf-8"))
        old_cases, old_metadata = cohort_cases(old_cohort)
        if table(old_config, "probe").get("include_numeric_controls", False):
            old_cases.extend(numeric_controls())
        old_by_id = {case.case_id: case for case in old_cases}
        old_selection = json.loads((source / "case_selection.json").read_text(encoding="utf-8"))
        if old_selection["selected_case_ids"] != [case.case_id for case in cases]:
            raise ValueError("Legacy resume selected case inventory changed")
        for case in cases:
            old = old_by_id.get(case.case_id)
            if old is None or any(getattr(old, field) != getattr(case, field)
                                  for field in ("prompt", "correct_answer", "lure_answer")):
                raise ValueError(f"Legacy resume case identity changed: {case.case_id}")
            if case.case_id in old_metadata:
                for field in (
                    "pair_id", "target_type", "semantic_group", "split", "condition", "dataset"
                ):
                    if old_metadata[case.case_id][field] != metadata[case.case_id][field]:
                        raise ValueError(f"Legacy resume case metadata changed: {case.case_id}")
    rows = json.loads(baseline_path.read_text(encoding="utf-8"))
    completed = validate_checkpoint_rows(rows, config, cases, metadata, requested)
    runtime_path = source / "runtime.json"
    runtime = (
        json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else None
    )
    return rows, completed, runtime


def numeric_behavior_row(response):
    """Strict final-only scoring, with truncation distinct from ordinary error."""
    row = response.as_dict()
    score_text = response.answer if response.enable_thinking else response.raw_text
    numeric_ok = strict_numeric_output(score_text)
    protocol_ok = response.thinking_protocol_ok is True
    label = strict_numeric_label(score_text, response.correct_answer, response.lure_answer)
    if response.hit_max_tokens:
        status, effective = "truncated", "truncated"
    elif not protocol_ok:
        status, effective = "invalid_protocol", "invalid"
    elif not numeric_ok:
        status, effective = "invalid_format", "invalid"
    else:
        status, effective = "completed", label
    row.update(
        {
            "legacy_answer_label": row["answer_label"],
            "strict_final_label": label,
            "answer_label": effective,
            "evaluation_label": effective,
            "scoring_status": status,
            "scored_text": score_text,
            "numeric_scoring_text": score_text,
            "strict_numeric_output": numeric_ok,
            "valid_complete_answer": status == "completed",
            "raw_contains_think_open": "<think>" in response.raw_text,
            "raw_contains_think_close": "</think>" in response.raw_text,
            "output_tokens_per_generation_second": (
                response.output_tokens / response.elapsed_seconds
                if response.elapsed_seconds > 0
                else None
            ),
            "generation_seconds_per_output_token": (
                response.elapsed_seconds / response.output_tokens
                if response.output_tokens > 0
                else None
            ),
        }
    )
    return row


def summarize_behavior(rows, fields):
    """Keep response repeats, unique cases, and semantic groups visibly distinct."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        item = dict(zip(fields, key, strict=True))
        item.update(
            {
                "n_responses": len(group),
                "n_cases": len({r["case_id"] for r in group}),
                "n_semantic_groups": len({r["semantic_group"] for r in group}),
                "n_valid_complete": sum(r["valid_complete_answer"] for r in group),
                "correct": sum(r["answer_label"] == "correct" for r in group),
                "lure": sum(r["answer_label"] == "lure" for r in group),
                "other_completed": sum(r["answer_label"] == "other" for r in group),
                "invalid": sum(r["answer_label"] == "invalid" for r in group),
                "truncated": sum(r["answer_label"] == "truncated" for r in group),
                "invalid_protocol": sum(r["scoring_status"] == "invalid_protocol" for r in group),
                "invalid_format": sum(r["scoring_status"] == "invalid_format" for r in group),
                "generation_seconds": sum(r["elapsed_seconds"] for r in group),
                "input_tokens": sum(r["input_tokens"] for r in group),
                "output_tokens": sum(r["output_tokens"] for r in group),
                "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in group),
                "mean_seconds_per_response": sum(r["elapsed_seconds"] for r in group) / len(group),
                "mean_output_tokens_per_response": sum(r["output_tokens"] for r in group)
                / len(group),
            }
        )
        item["output_tokens_per_generation_second"] = (
            item["output_tokens"] / item["generation_seconds"]
            if item["generation_seconds"] > 0
            else None
        )
        summaries.append(item)
    return summaries


def paired_mode_changes(rows):
    """Match off/on by exact case and seed, with invalid budgets kept visible."""
    paired = defaultdict(dict)
    for row in rows:
        paired[(row["case_id"], row["seed"])][row["enable_thinking"]] = row
    result = []
    for (case_id, seed), modes in sorted(paired.items()):
        if False not in modes or True not in modes:
            continue
        off, on = modes[False], modes[True]
        result.append(
            {
                "case_id": case_id,
                "seed": seed,
                "target_type": off["target_type"],
                "semantic_group": off["semantic_group"],
                "condition": off["condition"],
                "off_label": off["answer_label"],
                "on_label": on["answer_label"],
                "lure_to_correct": off["answer_label"] == "lure"
                and on["answer_label"] == "correct",
                "correct_to_wrong": off["answer_label"] == "correct"
                and on["answer_label"] in {"lure", "other"},
                "on_truncated": on["hit_max_tokens"],
                "on_valid": on["valid_complete_answer"],
                "off_seconds": off["elapsed_seconds"],
                "on_seconds": on["elapsed_seconds"],
                "on_reasoning_tokens": on["reasoning_tokens"],
            }
        )
    return result


def select_case_allowlist(cases, metadata, selection):
    """A budget retry can select a single condition without inventing its twin."""
    ids = selection.get("case_ids") if isinstance(selection, dict) else None
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(case_id, str) or not case_id for case_id in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("case_selection_path requires unique nonempty case_ids")
    unknown = set(ids) - set(metadata)
    if unknown:
        raise ValueError(f"Unknown selected case IDs: {sorted(unknown)}")
    wanted = set(ids)
    selected_cases = [case for case in cases if case.case_id in wanted]
    return selected_cases, {case.case_id: metadata[case.case_id] for case in selected_cases}


def run(config_path, output_root):
    config = load_toml(config_path)
    from experiments.runners.config import validate_provenance_assets

    provenance_validation = validate_provenance_assets(config, ROOT)
    cfg, gen, probe = (table(config, k) for k in ("model", "generation", "probe"))
    if not isinstance(gen.get("seeds"), list) or any(
        type(seed) is not int for seed in gen["seeds"]
    ):
        raise ValueError("generation seeds must be integers, not booleans or strings")
    seeds = list(gen["seeds"])
    policy = effective_generation_policy(gen)
    configured_modes = gen.get("enable_thinking", False)
    modes = configured_modes if isinstance(configured_modes, list) else [configured_modes]
    if not modes or any(type(mode) is not bool for mode in modes) or len(set(modes)) != len(modes):
        raise ValueError("enable_thinking must be one boolean or a unique nonempty boolean list")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Unique nonempty generation seeds required")
    max_new_tokens = int(gen["max_new_tokens"])
    if max_new_tokens < 1:
        raise ValueError("Positive max_new_tokens required")
    for mode in modes:
        field = "thinking_max_new_tokens" if mode else "non_thinking_max_new_tokens"
        if int(gen.get(field, max_new_tokens)) < 1:
            raise ValueError(f"Positive {field} required")
    if probe.get("cohort_path"):
        path = Path(probe["cohort_path"])
        path = path if path.is_absolute() else ROOT / path
        cohort = json.loads(path.read_text(encoding="utf-8"))
    else:
        cohort = load_cohort(
            seed=int(probe.get("split_seed", 20261004)),
            include_role_extension=bool(probe.get("include_role_extension", False)),
        )
    cases, metadata = cohort_cases(cohort)
    pair_by_id = {p["pair_id"]: p for p in cohort["pairs"]}
    for case in cases:
        pair = pair_by_id[case.pair_id]
        metadata[case.case_id]["source_kind"] = pair.get("pair_kind", "unspecified")
        metadata[case.case_id]["source_screening_status"] = pair.get(
            "source_screening_status", "unspecified"
        )
        metadata[case.case_id]["evaluation_role"] = pair.get("evaluation_role", "development")
    if probe.get("include_numeric_controls", False):
        for case in numeric_controls():
            cases.append(case)
            metadata[case.case_id] = {
                "pair_id": "",
                "target_type": "numeric_control",
                "semantic_group": case.case_id,
                "split": "control",
                "condition": "numeric_control",
                "dataset": "numeric_control",
                "known_development": False,
                "source_kind": "arithmetic_control",
                "source_screening_status": "diagnostic_control",
                "evaluation_role": "diagnostic_control",
            }
    original_n_cases = len(cases)
    case_selection = None
    if probe.get("case_selection_path"):
        path = Path(probe["case_selection_path"])
        if not path.is_absolute():
            path = ROOT / path
        case_selection = json.loads(path.read_text(encoding="utf-8"))
        cases, metadata = select_case_allowlist(cases, metadata, case_selection)
    if not cases:
        raise ValueError("A nonempty behavior case inventory is required")
    requested = requested_response_keys(config, cases, case_selection)
    destination = output_root / run_name(config)
    destination.mkdir(parents=True, exist_ok=True)
    if provenance_validation:
        write_json(destination / "provenance_validation.json", provenance_validation)
    run_config = table(config, "run")
    resume = run_config.get("resume", False)
    if type(resume) is not bool:
        raise ValueError("[run] resume must be an explicit boolean")
    if run_config.get("resume_from") and not resume:
        raise ValueError("resume_from requires resume = true")
    manifest = checkpoint_manifest(config, cases, metadata, requested)
    rows, completed, old_runtime = [], set(), None
    if resume:
        source = Path(run_config.get("resume_from", destination))
        if not source.is_absolute():
            source = ROOT / source
        rows, completed, old_runtime = restore_checkpoint(
            source, config, cases, metadata, manifest, requested
        )
    resumed_responses = len(rows)
    write_json(destination / "config_snapshot.json", config)
    write_json(destination / "cohort.json", cohort)
    write_json(destination / "checkpoint_manifest.json", manifest)
    write_json(
        destination / "case_selection.json",
        {
            "source_path": probe.get("case_selection_path"),
            "source_selection": case_selection,
            "original_n_cases": original_n_cases,
            "selected_case_ids": [case.case_id for case in cases],
            "partial_pairs_allowed": True,
            "selected_attempt_keys": [list(key) for key in sorted(requested)],
        },
    )
    # Baseline rows are the behavior outputs; responses.json is intentionally the
    # empty intervention table. Persist restored attempts before loading a GPU.
    write_json(destination / "baselines.json", rows)
    write_json(destination / "responses.json", [])
    started = time.perf_counter()
    model_id, dtype = str(cfg["id"]), str(cfg.get("dtype", "auto"))
    total = len(requested)
    model = tokenizer = None
    load_seconds = 0.0
    try:
        if len(completed) < total:
            model, tokenizer = load_qwen_text_generation_model(
                model_id,
                dtype=recommended_dtype_name() if dtype == "auto" else dtype,
                device_map=cfg.get("device_map", "auto"),
            )
            load_seconds = time.perf_counter() - started
            model.eval()
            revision = getattr(model.config, "_commit_hash", None)
            if (rows and old_runtime and old_runtime.get("model_revision") is not None
                    and revision != old_runtime["model_revision"]):
                raise ValueError("Model revision changed since the saved response checkpoint")
            runtime = {
                "model_id": model_id,
                "model_revision": revision,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "modes": modes,
                "seeds": seeds,
                "max_new_tokens": max_new_tokens,
                "effective_generation_policy": policy,
                "sampling_parameters_by_mode": {
                    str(mode): qwen_recommended_sampling_kwargs(mode) if policy["do_sample"]
                    else {} for mode in modes
                },
                "scoring": "off_whole_raw_numeric_on_whole_parsed_final_numeric",
            }
            write_json(destination / "runtime.json", runtime)
        elif old_runtime is not None:
            write_json(destination / "runtime.json", old_runtime)
        for case in cases:
            for mode in modes:
                budget = int(
                    gen.get(
                        "thinking_max_new_tokens" if mode else "non_thinking_max_new_tokens",
                        max_new_tokens,
                    )
                )
                for seed in seeds:
                    key = (case.case_id, mode, seed)
                    if key in completed or key not in requested:
                        continue
                    response = generate_qwen_text_response(
                        model,
                        tokenizer,
                        case,
                        model_id=model_id,
                        enable_thinking=mode,
                        system_prompt=str(gen.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
                        max_new_tokens=budget,
                        do_sample=policy["do_sample"],
                        generation_kwargs={"num_beams": policy["num_beams"]},
                        seed=seed,
                    )
                    rows.append(
                        {
                            **numeric_behavior_row(response),
                            **metadata[case.case_id],
                            "token_budget": budget,
                            "effective_generation_policy": policy,
                        }
                    )
                    # A crash midway through one case must not lose its earlier
                    # modes/seeds. Never mark progress ahead of the durable rows.
                    validate_checkpoint_rows([rows[-1]], config, cases, metadata, requested)
                    write_json(destination / "baselines.json", rows)
                    completed.add(key)
                    elapsed = time.perf_counter() - started
                    write_json(
                        destination / "progress.json",
                        {
                            "stage": "behavior", "completed": len(completed), "total": total,
                            "n_baselines": len(rows), "n_responses": 0,
                            "resumed_responses": resumed_responses,
                            "new_responses_this_invocation": len(rows) - resumed_responses,
                            "elapsed_seconds": elapsed,
                            "estimated_generation_seconds_remaining": (
                                sum(r["elapsed_seconds"] for r in rows) / len(rows)
                                * (total - len(completed))
                            ),
                            "completion_key_schema": ["case_id", "enable_thinking", "seed"],
                        },
                    )
            elapsed = time.perf_counter() - started
            print(f"[behavior] {case.case_id}: {len(rows)}/{total}; {elapsed:.1f}s", flush=True)
        paired = paired_mode_changes(rows)
        write_json(destination / "paired_mode_changes.json", paired)
        summary = {
            "mode": "cohort_reasoning_behavior",
            "model_id": model_id,
            "thinking_modes": modes,
            "effective_generation_policy": policy,
            "n_cases": len(cases),
            "n_pairs": len({metadata[c.case_id]["pair_id"] for c in cases if c.pair_id}),
            "n_semantic_groups": len({metadata[c.case_id]["semantic_group"] for c in cases}),
            "original_n_cases": original_n_cases,
            "original_n_pairs": len(cohort["pairs"]),
            "case_selection_path": probe.get("case_selection_path"),
            "cohort_path": probe.get("cohort_path"),
            "evaluation_roles": sorted({metadata[c.case_id]["evaluation_role"] for c in cases}),
            "resume_enabled": resume,
            "resumed_responses": resumed_responses,
            "new_responses_this_invocation": len(rows) - resumed_responses,
            "completion_key_schema": ["case_id", "enable_thinking", "seed"],
            "n_baselines": len(rows),
            "n_interventions": 0,
            "n_generated_interventions": 0,
            "n_noop_reused": 0,
            "identity_mismatches": None,
            "selections": {},
            "per_case": [],
            "transfer_matrix": [],
            "elapsed_seconds": time.perf_counter() - started,
            "model_load_seconds": load_seconds,
            "generation_seconds": sum(r["elapsed_seconds"] for r in rows),
            "strict_numeric_errors": sum(not r["strict_numeric_output"] for r in rows),
            "invalid_protocol": sum(r["scoring_status"] == "invalid_protocol" for r in rows),
            "truncated": sum(r["hit_max_tokens"] for r in rows),
            "type_results": summarize_behavior(rows, ("target_type", "condition", "mode", "split")),
            "dataset_results": summarize_behavior(rows, ("dataset", "condition", "mode")),
            "source_kind_results": summarize_behavior(rows, ("source_kind", "condition", "mode")),
            "case_results": summarize_behavior(
                rows, ("case_id", "target_type", "condition", "mode")
            ),
            "paired_lure_to_correct": sum(r["lure_to_correct"] for r in paired),
            "paired_n": len(paired),
            "interpretation_limit": (
                "Development behavior on the same prompts without answer choices. "
                "Seeds are repeats, not independent questions; semantic groups determine "
                "independence. Truncated and protocol/format failures are reported separately "
                "and never scored correct. "
                "Output-token throughput includes prefill time, not isolated decode speed. "
                "Qwen generation raw_text can reconstruct an opening think tag supplied "
                "in the prompt. Allowlisted budget retries may contain partial pairs and "
                "are conditioned on earlier outcomes, not new independent evaluation questions."
            ),
        }
        write_json(destination / "summary.json", summary)
        write_json(
            destination / "progress.json",
            {
                "stage": "complete",
                "completed": total,
                "total": total,
                "n_baselines": len(rows),
                "n_responses": 0,
                "elapsed_seconds": summary["elapsed_seconds"],
                "resumed_responses": resumed_responses,
                "new_responses_this_invocation": len(rows) - resumed_responses,
            },
        )
        print(f"DONE {model_id}: {len(rows)} behavior responses", flush=True)
        return destination
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)

"""Audit CRT greedy artifacts without changing original responses or labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runners.config import validate_provenance_assets  # noqa: E402
from scripts.analyze_overnight_run import atomic_json  # noqa: E402

NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
LABEL_NUMBER = re.compile(
    rf"\$?\s*({NUMBER})(?:st|nd|rd|th)?(?:\s*(?:dollars?|usd|seconds?|minutes?|hours?|days?|weeks?|"
    r"months?|years?|cents?))?",
    re.IGNORECASE,
)
FORMAT_DIAGNOSTIC_ROLE = "exploratory_answer_format_loop_conditional_diagnostic"
DOLLAR_ANSWER = re.compile(rf"(?:\$[ \t]*)?({NUMBER})(?:[ \t]+(?:dollars?|usd))?", re.IGNORECASE)
DOLLAR_LABEL = re.compile(
    rf"(?:\$\s*({NUMBER})|({NUMBER})\s+(?:dollars?|usd))", re.IGNORECASE
)


def strip_stop_suffixes(text):
    text = text.strip()
    while True:
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if text.endswith(marker):
                text = text[: -len(marker)].strip()
                break
        else:
            return text


def numeric_value(text, *, label=False):
    """Keep label units' numeric scale; never turn cents into dollars implicitly."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not label:
        # Native Qwen decoding can append both terminators. Strip only known
        # suffix markers, repeatedly, without removing explanatory body text.
        text = strip_stop_suffixes(text)
        match = re.fullmatch(NUMBER, text)
        return Decimal(text) if match else None
    match = LABEL_NUMBER.fullmatch(text)
    return Decimal(match.group(1)) if match else None


def currency_value(text):
    """Whole final only: plain number/$/dollar/USD, never convert cents or extract prose."""
    if not isinstance(text, str):
        return None
    match = DOLLAR_ANSWER.fullmatch(strip_stop_suffixes(text))
    return Decimal(match.group(1)) if match else None


def dollar_label_value(text):
    if not isinstance(text, str):
        return None
    match = DOLLAR_LABEL.fullmatch(text.strip())
    return Decimal(match.group(1) or match.group(2)) if match else None


def currency_auxiliary(row, text):
    """An opt-in, dollar-native secondary score; strict scoring is never replaced."""
    correct, lure = (dollar_label_value(row[key]) for key in ("correct_answer", "lure_answer"))
    value = currency_value(text)
    if row["family"] != "crt_difference" or correct is None or lure is None or correct == lure:
        status, label = "not_applicable", "not_applicable"
    elif row["hit_max_tokens"]:
        status, label = "truncated", "truncated"
    elif row.get("thinking_protocol_ok") is not True:
        status, label = "invalid_protocol", "invalid"
    elif value is None:
        status, label = "invalid_format", "invalid"
    else:
        status = "completed"
        label = "correct" if value == correct else "lure" if value == lure else "other"
    return {
        "currency_auxiliary_status": status,
        "currency_auxiliary_label": label,
        "currency_auxiliary_valid_complete": status == "completed",
        "currency_auxiliary_numeric_value": str(value) if status == "completed" else None,
        "completed_final_answer": (
            not row["hit_max_tokens"]
            and row.get("thinking_protocol_ok") is True
            and bool(strip_stop_suffixes(text))
        ),
    }


def scored_row(row, *, diagnostic=None):
    """Numeric whole-final answer and legacy semantic scoring remain separate."""
    result = dict(row)
    text = row["answer"] if row["enable_thinking"] else row["raw_text"]
    value = numeric_value(text)
    correct, lure = (
        numeric_value(row[key], label=True) for key in ("correct_answer", "lure_answer")
    )
    if correct is None or lure is None or correct == lure:
        raise ValueError(f"Ambiguous/non-numeric CRT labels: {row['case_id']}")
    if row["hit_max_tokens"]:
        status, label = "truncated", "truncated"
    elif row.get("thinking_protocol_ok") is not True:
        status, label = "invalid_protocol", "invalid"
    elif value is None:
        status, label = "invalid_format", "invalid"
    else:
        status = "completed"
        label = "correct" if value == correct else "lure" if value == lure else "other"
    result.update(
        legacy_answer_label=row["answer_label"],
        answer_label=label,
        strict_final_label=label,
        scoring_status=status,
        numeric_scoring_text=text,
        strict_numeric_output=value is not None,
        valid_complete_answer=status == "completed",
        condition="trap",
        target_type=row["family"],
        evaluation_role="external_source_behavior_diagnostic",
    )
    if diagnostic is not None:
        result.update(
            evaluation_role=FORMAT_DIAGNOSTIC_ROLE,
            diagnostic_group=diagnostic["case_groups"][row["case_id"]],
            system_variant=diagnostic["system_variant"],
            pool_with_main=False,
            independent_generalization=False,
            diagnostic_case_selection_sha256=diagnostic["case_selection_sha256"],
            diagnostic_source_run_name=diagnostic["source_run_name"],
        )
        result.update(currency_auxiliary(row, text))
    return result


def diagnostic_context(config, manifest, case_ids):
    """Require the exact frozen 6-failure/6-control inventory for the opt-in diagnosis."""
    role = config.get("probe", {}).get("evaluation_role")
    if role != FORMAT_DIAGNOSTIC_ROLE:
        if manifest.get("evaluation_role") == FORMAT_DIAGNOSTIC_ROLE:
            raise ValueError("Diagnostic manifest requires the matching opt-in config role")
        return None
    diagnostic = config.get("diagnostic", {})
    if (manifest.get("evaluation_role") != role
            or manifest.get("diagnostic_metadata") != diagnostic
            or manifest.get("system_prompt") != config["generation"].get("system_prompt")):
        raise ValueError("Diagnostic role/settings must match the recorded manifest")
    if (diagnostic.get("currency_auxiliary_scoring") is not True
            or diagnostic.get("pool_with_main") is not False
            or diagnostic.get("independent_generalization") is not False
            or not isinstance(diagnostic.get("source_run_name"), str)
            or not diagnostic["source_run_name"]
            or diagnostic.get("system_variant") not in {
                "equivalent_decimals", "relaxed_instruction"
            }):
        raise ValueError("Explicit nonpooled exploratory diagnostic settings required")
    expected_budget = 4096 if manifest["thinking_modes"] == [True] else 64
    if (manifest["seeds"] != [42]
            or manifest["thinking_modes"] not in ([False], [True])
            or manifest["max_new_tokens"] != expected_budget):
        raise ValueError("Format diagnostic requires seed42 and separate ON4096/OFF64 runs")
    receipt = validate_provenance_assets(config, ROOT).get("case_selection")
    if not receipt:
        raise ValueError("Diagnostic case selection requires frozen SHA256 provenance")
    selection = json.loads(Path(receipt["path"]).read_text(encoding="utf-8"))
    if (selection.get("source_model_id", manifest["model_ids"][0]) != manifest["model_ids"][0]
            or selection.get("diagnostic_source_run_name", diagnostic["source_run_name"])
            != diagnostic["source_run_name"]):
        raise ValueError("Diagnostic frozen source model/run metadata does not match")
    groups = selection.get("case_groups")
    if (selection.get("evaluation_role") != role
            or selection.get("case_ids") != case_ids
            or not isinstance(groups, dict) or set(groups) != set(case_ids)
            or len(case_ids) != 12
            or list(groups.values()).count("previous_loop_failure") != 6
            or list(groups.values()).count("previous_completed_control") != 6):
        raise ValueError("Diagnostic requires all frozen six failures and six completed controls")
    return {
        "case_groups": groups,
        "system_variant": diagnostic["system_variant"],
        "case_selection_sha256": receipt["sha256"],
        "source_run_name": diagnostic["source_run_name"],
        "evaluation_role": role,
        "pool_with_main": False,
        "independent_generalization": False,
    }


def summarize_diagnostic(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["diagnostic_group"], row["mode"])].append(row)
    summaries = []
    for (group, mode), members in sorted(grouped.items()):
        item = summarize(members)[0]
        item.update(
            diagnostic_group=group,
            evaluation_role=FORMAT_DIAGNOSTIC_ROLE,
            system_variant=members[0]["system_variant"],
            pool_with_main=False,
            independent_generalization=False,
            completed_final_answers=sum(row["completed_final_answer"] for row in members),
        )
        for label in ("correct", "lure", "other", "truncated", "not_applicable"):
            item["currency_auxiliary_" + label] = sum(
                row["currency_auxiliary_label"] == label for row in members
            )
        for status in ("invalid_format", "invalid_protocol"):
            item["currency_auxiliary_" + status] = sum(
                row["currency_auxiliary_status"] == status for row in members
            )
        summaries.append(item)
    return summaries


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_id"], row["family"], row["mode"])].append(row)
    result = []
    for (model, family, mode), values in sorted(groups.items()):
        result.append(
            {
                "model_id": model,
                "target_type": family,
                "mode": mode,
                "condition": "trap",
                "n_responses": len(values),
                "n_cases": len({r["case_id"] for r in values}),
                "correct": sum(r["answer_label"] == "correct" for r in values),
                "lure": sum(r["answer_label"] == "lure" for r in values),
                "other_completed": sum(r["answer_label"] == "other" for r in values),
                "truncated": sum(r["scoring_status"] == "truncated" for r in values),
                "invalid_protocol": sum(r["scoring_status"] == "invalid_protocol" for r in values),
                "invalid_format": sum(r["scoring_status"] == "invalid_format" for r in values),
                "legacy_semantic_correct": sum(
                    r["legacy_answer_label"] == "correct" for r in values
                ),
                "mean_seconds_per_response": sum(r["elapsed_seconds"] for r in values)
                / len(values),
            }
        )
    return result


def analyze(run_dir, *, generated_root=None):
    run_dir = Path(run_dir)
    artifacts = run_dir / "artifacts" if (run_dir / "artifacts").is_dir() else run_dir
    paths = {name: artifacts / name for name in ("responses.json", "manifest.json", "config.toml")}
    if not paths["config.toml"].is_file():
        # The JSON-only recovery archive intentionally omits TOML. The exact
        # submitted config was already saved locally by the launcher.
        paths["config.toml"] = run_dir / "config.toml"
    rows = json.loads(paths["responses.json"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
    config = tomllib.loads(paths["config.toml"].read_text(encoding="utf-8"))
    policy = manifest.get("effective_generation_policy", {})
    if (
        manifest.get("job") != "crt_text_responses"
        or policy.get("do_sample") is not False
        or policy.get("num_beams") != 1
        or manifest.get("output_mode") != "free"
        or config.get("generation", {}).get("do_sample") is not False
    ):
        raise ValueError("Adapter requires explicitly recorded free-answer greedy decoding")
    if config["run"]["name"] != manifest["run_name"]:
        raise ValueError("Config/manifest run names disagree")
    seeds, modes = manifest["seeds"], manifest["thinking_modes"]
    case_ids, models = manifest["selected_case_ids"], manifest["model_ids"]
    generation = config["generation"]
    configured_models = config["model"].get("ids")
    if isinstance(configured_models, str):
        configured_models = [configured_models]
    if (
        models != configured_models
        or seeds != generation.get("seeds", [42])
        or modes != generation.get("thinking_modes", [False, True])
        or manifest["max_new_tokens"] != generation.get("max_new_tokens", 4096)
        or generation.get("num_beams", 1) != 1
        or manifest.get("max_retries") != 0
    ):
        raise ValueError("Config/manifest generation/model settings disagree")
    if len(models) != 1:
        raise ValueError("Exact greedy budget retry currently requires one model per run")
    if (
        len(seeds) != 1
        or type(seeds[0]) is not int
        or any(type(mode) is not bool for mode in modes)
        or not modes
        or len(set(modes)) != len(modes)
        or not case_ids
        or len(set(case_ids)) != len(case_ids)
    ):
        raise ValueError("Invalid greedy inventory/modes/seed manifest")
    if len(case_ids) != manifest["n_cases"]:
        raise ValueError("Manifest case count mismatch")
    expected = {
        (model, case, mode, seeds[0]) for model in models for case in case_ids for mode in modes
    }
    keys = []
    for row in rows:
        if (
            type(row.get("enable_thinking")) is not bool
            or type(row.get("seed")) is not int
            or type(row.get("hit_max_tokens")) is not bool
        ):
            raise ValueError("Response key/status types are invalid")
        if row.get("mode") != ("thinking" if row["enable_thinking"] else "non_thinking"):
            raise ValueError("Response mode disagrees with enable_thinking")
        keys.append((row["model_id"], row["case_id"], row["enable_thinking"], row["seed"]))
    if (
        not manifest.get("finished_at")
        or manifest.get("n_responses") != len(rows)
        or len(keys) != len(set(keys))
        or set(keys) != expected
    ):
        raise ValueError("Incomplete or duplicate/mismatched response inventory")
    dataset_path = ROOT / "src/mindscopex_analysis/data" / (manifest["dataset"] + ".json")
    if dataset_path.is_file():
        source = json.loads(dataset_path.read_text(encoding="utf-8"))
        by_id = {case["case_id"]: case for case in source["cases"]}
        for row in rows:
            original = by_id.get(row["case_id"])
            if original is None or any(
                row[key] != original[key] for key in ("family", "correct_answer", "lure_answer")
            ):
                raise ValueError("Original dataset IDs/labels changed")
    diagnostic = diagnostic_context(config, manifest, case_ids)
    scored = [scored_row(row, diagnostic=diagnostic) for row in rows]
    behavior = summarize(scored)
    truncated = [r for r in scored if r["enable_thinking"] and r["hit_max_tokens"]]
    generation_seconds = sum(r["elapsed_seconds"] for r in scored)
    analysis = {
        "run_dir": str(run_dir),
        "run_name": manifest["run_name"],
        "job": "crt_text_responses",
        "layer": None,
        "analyzed_at": datetime.now(timezone(timedelta(hours=9))).isoformat(),
        "effective_generation_policy": policy,
        "groups": [],
        "feature_sets": {},
        "counts": {
            "baselines": len(rows),
            "interventions": 0,
            "audit_source": "responses",
            "invalid_numeric": sum(not r["strict_numeric_output"] for r in scored),
            "truncated": sum(r["hit_max_tokens"] for r in scored),
        },
        "timing": {
            "elapsed_seconds": manifest.get("elapsed_seconds"),
            "generation_seconds": generation_seconds,
            "mean_response_seconds": generation_seconds / max(1, len(rows)),
        },
        "signals": {
            "reasoning_truncated_cases": len({r["case_id"] for r in truncated}),
            "improved_case_arms": 0,
            "harmed_case_arms": 0,
        },
        "behavior_summary": behavior,
        "behavior": behavior,
        "baseline_audit": {
            "invalid_numeric": sum(not r["strict_numeric_output"] for r in scored),
            "truncated": sum(r["hit_max_tokens"] for r in scored),
            "thinking_mode_responses": sum(r["enable_thinking"] for r in scored),
        },
        "summary": {
            "mode": "crt_text_responses",
            "model_ids": models,
            "dataset": manifest["dataset"],
            "n_cases": len(case_ids),
            "case_results": behavior,
            "effective_generation_policy": policy,
        },
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "interpretation_limit": (
            "External-source CRT behavior on original IDs; not unseen final evaluation. "
            "Original semantic labels and strict whole-final numeric scoring are separate. "
            "Truncation/protocol/format failures never count as completed correct. "
            "Numeric values use the label's native unit scale, with no unit conversion."
        ),
    }
    if diagnostic is not None:
        diagnostic_summary = summarize_diagnostic(scored)
        analysis.update(
            evaluation_role=FORMAT_DIAGNOSTIC_ROLE,
            pool_with_main=False,
            independent_generalization=False,
            diagnostic_context=diagnostic,
            diagnostic_group_summary=diagnostic_summary,
        )
        analysis["summary"].update(
            evaluation_role=FORMAT_DIAGNOSTIC_ROLE,
            pool_with_main=False,
            independent_generalization=False,
            system_variant=diagnostic["system_variant"],
            diagnostic_group_summary=diagnostic_summary,
        )
        analysis["interpretation_limit"] = (
            "Exploratory conditional answer-format/termination diagnosis on six known loop "
            "failures and six previously completed controls from one known CRT family. "
            "Not a fresh benchmark and never pooled with main CRT performance. Strict numeric "
            "scoring is unchanged; dollar-native whole-final currency scoring is secondary. "
            "Correct-looking numbers inside unfinished reasoning never count as final answers."
        )
    atomic_json(run_dir / "analysis.json", analysis)
    atomic_json(artifacts / "scored_behavior.json", scored)
    generated_root = (
        Path(generated_root)
        if generated_root is not None
        else (ROOT / "experiments/assets/overnight_generated")
    )
    atomic_json(
        generated_root / (manifest["run_name"] + "_truncated_cases.json"),
        {
            "case_ids": sorted({r["case_id"] for r in truncated}),
            "attempt_keys": [
                {"case_id": r["case_id"], "enable_thinking": True, "seed": r["seed"]}
                for r in truncated
            ],
            "source_run": str(run_dir),
            "source_run_name": manifest["run_name"],
            "source_model_id": models[0],
            "effective_generation_policy": policy,
            "selection": "Exact ON case/seed length-limit failures; not a new evaluation set",
        },
    )
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve())
    print(json.dumps({"run": result["run_name"], "signals": result["signals"]}))


if __name__ == "__main__":
    main()
